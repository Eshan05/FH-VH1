"""Pack an aligned aerial view and its source into one video. One PTS per sample."""

import json
import math
import subprocess
from fractions import Fraction

import cv2
import numpy as np

from ..shared.level_inputs import digest
from ..shared.road_geometry import RoadGeometry, transform

WIDTH, HEIGHT = 1600, 1080
BACKGROUND = (24, 22, 18)  # BGR


def viewport(data):
    road = data["map"]
    layers = list(road["corridors"].values()) + [road["core"]]
    layers.extend(b["ring"] for b in road["bands"])
    layers.extend([s["point"] for s in e["samples"]] for e in data["events"])
    for t in data["frameSeries"]:
        layers.extend(span["points"] for span in t["spans"])
        if t["queued"]:
            layers.append([q["point"] for q in t["queued"]])
    points = np.vstack(layers)
    center = (points.max(0) + points.min(0)) / 2
    scale = min((np.array([WIDTH, HEIGHT]) - 128) / np.ptp(points, axis=0))
    screen = np.diag([scale, -scale, 1.0])
    screen[:2, 2] = [WIDTH / 2, HEIGHT / 2] - np.array([scale, -scale]) * center
    return screen


def check_projection(data, world, poses):
    """Confirm the displayed points and camera box centres share a registration."""
    samples = [s for e in data["events"] for s in e["samples"]]
    if not samples:
        return None
    indices = [s["index"] for s in samples]
    boxes = np.asarray([s["box"] for s in samples])
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    point = np.array([(*s["point"], 1.0) for s in samples])
    inverse = np.linalg.inv(world @ poses)
    raw = (inverse[indices] @ point[:, :, None])[:, :, 0]
    residual = np.linalg.norm(raw[:, :2] / raw[:, 2:] - centres, axis=1)
    # The handoff rounds each box coordinate to 0.1 native pixels.
    if not np.isfinite(residual).all() or residual.max() > 0.1:
        raise ValueError("Camera observations do not project to the registered map")
    return round(float(residual.max()), 5)


def plate(data, screen):
    """Feather off-road context; keep the full-resolution camera view untouched."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    road = data["map"]
    for ring in [road["core"], *road["corridors"].values()]:
        pts = np.rint(transform(screen, ring)).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255)
    metres = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5) / screen[0, 0]
    return np.round(222 * np.clip(1 - metres / 46, 0, 1) ** 1.7).astype(np.uint8)


def camera_frames(recording, ticks, video, frames, hashes):
    if frames is not None:
        index = json.loads(hashes.read_bytes())
        for f in ticks:
            path = frames / f"{f}.jpg"
            if digest(path) != index.get(str(f)):
                raise ValueError(f"Wrong source image at frame {f}")
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (
                round(min(recording.width, WIDTH) * recording.height / recording.width),
                min(recording.width, WIDTH),
            ):
                raise ValueError(f"Invalid source dimensions at frame {f}")
            yield image
        return
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if (
            not cap.isOpened()
            or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != recording.frames
            or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != recording.width
            or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != recording.height
            or not math.isclose(
                cap.get(cv2.CAP_PROP_FPS),
                recording.nominal_fps / recording.seconds_per_nominal_second,
                abs_tol=0.001,
            )
        ):
            raise ValueError("Expected the untrimmed source recording")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, ticks[0]):
            raise ValueError("Cannot position source video")
        current = ticks[0]
        for f in ticks:
            while current < f:
                if not cap.grab():
                    raise ValueError(f"Missing source frame {current}")
                current += 1
            ok, image = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f + 1:
                raise ValueError(f"Cannot decode source frame {f}")
            current += 1
            yield image
    finally:
        cap.release()


def encode(run, data, config, output, video, frames, hashes):
    r = config.recording
    ticks = [f["sourceFrame"] for f in data["frameSeries"]]
    transforms = np.loadtxt(run / "transforms.txt", delimiter=",", ndmin=2)
    if transforms.shape != (len(ticks), 10) or not np.array_equal(
        transforms[:, 0], ticks
    ):
        raise ValueError("Registration and image clocks differ")
    screen = viewport(data)
    field = plate(data, screen)
    camera_h = 2 * round(WIDTH * r.height / r.width / 2)
    fps = Fraction(r.nominal_fps, r.stride) / Fraction(
        str(r.seconds_per_nominal_second)
    )
    data["map"].update(
        width=WIDTH,
        height=HEIGHT,
        cameraHeight=camera_h,
        fps=float(fps),
        left=float(screen[0, 2]),
        top=float(screen[1, 2]),
        scale=float(screen[0, 0]),
    )
    world = RoadGeometry(config).geo @ np.diag([1 / r.scale, 1 / r.scale, 1])
    poses = transforms[:, 1:].reshape(-1, 3, 3)
    data["meta"]["maxReprojectionPx"] = check_projection(data, world, poses)
    camera = np.diag([r.width / WIDTH, r.height / camera_h, 1])
    size = (WIDTH, HEIGHT)
    frame = np.empty((HEIGHT + camera_h, WIDTH, 3), np.uint8)
    projection, raw = frame[:HEIGHT], frame[HEIGHT:]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{WIDTH}x{HEIGHT + camera_h}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-crf",
        "19",
        "-g",
        str(max(1, round(fps * 2))),
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    source = camera_frames(r, ticks, video, frames, hashes)
    if video is not None:
        from .replay_crops import with_crops

        source = with_crops(source, data, output.parent)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for i, (image, pose) in enumerate(zip(source, poses, strict=True)):
            cv2.resize(image, (WIDTH, camera_h), dst=raw, interpolation=cv2.INTER_AREA)
            pose = screen @ world @ pose @ camera
            cv2.warpPerspective(
                raw, pose, size, dst=projection, borderMode=cv2.BORDER_REPLICATE
            )
            # Fade the irregular edge of the actual image footprint into the map.
            corners = [[0, 0], [WIDTH, 0], [WIDTH, camera_h], [0, camera_h]]
            mask = np.zeros((HEIGHT // 4, WIDTH // 4), np.uint8)
            cv2.fillConvexPoly(
                mask, np.rint(transform(pose, corners) / 4).astype(np.int32), 255
            )
            edge = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            weight = cv2.min(
                field, cv2.resize(np.minimum(edge * 20, 255).astype(np.uint8), size)
            )
            alpha = cv2.merge([weight] * 3)
            cv2.multiply(projection, alpha, dst=projection, scale=1 / 255)
            cv2.add(projection, BACKGROUND, dst=projection)
            pipe.stdin.write(memoryview(frame).cast("B"))
            if (i + 1) % 250 == 0:
                print(f"Encoded {i + 1}/{len(ticks)} paired samples", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("FFmpeg did not finish the synchronized replay")
    check = cv2.VideoCapture(str(output))
    try:
        if (
            not check.isOpened()
            or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(ticks)
            or not math.isclose(check.get(cv2.CAP_PROP_FPS), float(fps), abs_tol=0.0001)
        ):
            raise ValueError("Encoded media does not match analysis clock")
    finally:
        check.release()
