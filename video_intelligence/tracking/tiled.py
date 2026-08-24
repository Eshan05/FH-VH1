"""Collect native detections and L1 FastTrack once for shared offline analysis."""

import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..shared.level_config import Recording
from ..shared.level_inputs import digest
from .tracking_methods import HIGH, TRACKING

LOW = 0.15


class Registration:
    """Native current-to-reference homography using only background features."""

    @staticmethod
    def reduced(image):
        return cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv2.INTER_AREA,
        )

    def __init__(self, reference, roads):
        self.gray = self.reduced(reference)
        mask = np.full_like(self.gray, 255)
        for road in roads:
            cv2.fillPoly(mask, [road // 2], 0)
        mask = cv2.erode(mask, np.ones((41, 41), np.uint8))
        self.points = cv2.goodFeaturesToTrack(self.gray, 2500, 0.01, 9, mask=mask)
        if self.points is None:
            raise ValueError("No reference features")

    def estimate(self, image, frame):
        pts = self.points
        current = self.reduced(image)
        p, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, current, pts, None)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, self.gray, p, None)
        valid = (forward.ravel() > 0) & (reverse.ravel() > 0)
        valid &= np.linalg.norm(back - pts, axis=2).ravel() < 0.6
        train = valid & (np.arange(len(pts)) % 4 != 0)
        test = valid & ~train
        if train.sum() < 250 or not test.any():
            raise ValueError(f"Insufficient registration features at {frame}")
        h, inliers = cv2.findHomography(p[train], pts[train], cv2.RANSAC, 1.25)
        if h is None or inliers.sum() < 250:
            raise ValueError(f"Registration failed at {frame}")
        # Neither the fit nor RANSAC sees the reserved features. Express both
        # the residual and the matrix in source pixels, never in map pixels.
        err = 2 * np.linalg.norm(
            cv2.perspectiveTransform(p[test], h) - pts[test], axis=2
        )
        median = float(np.median(err))
        if not np.isfinite(median) or median > 1.0:
            raise ValueError(f"Unstable registration at {frame}: {median:.2f} px")
        native = np.diag([2, 2, 1]) @ h @ np.diag([0.5, 0.5, 1])
        return native, int(inliers.sum()), median


class FastTrack:
    """One L1 tracker, class vote history and public ID namespace per clip."""

    def __init__(self):
        from .. import l1

        self.tracker = l1.make_tracker("fasttrack", HIGH, LOW, 30, "0")
        self.votes = defaultdict(Counter)
        self.ids = {}

    def update(self, boxes, image):
        # L1's public Track omits the detector index. Retain that last FastTrack
        # column before class voting, so one proposal can never feed two IDs.
        rows = self.tracker.update(boxes, image)
        self.proposals = [int(row[7]) for row in rows]
        return rows

    def step(self, detections, image):
        from .. import l1

        tracks = l1.update_tracker(self, detections, image, l1.EDNET_CANONICAL_NAMES)
        for track, i in zip(tracks, self.proposals, strict=True):
            if (
                not 0 <= i < len(detections)
                or detections.classes[i] != track.class_id
                or detections.scores[i] != track.confidence
            ):
                raise ValueError("FastTrack returned an inconsistent detection index")
        return l1.compact_track_ids(
            l1.smooth_track_classes(tracks, self.votes), self.ids
        )


@dataclass
class Capture:
    recording: Recording
    names: list[str]
    provenance: dict
    # Rows: source frame, inliers, median check error, 3x3 native registration.
    alignment: np.ndarray
    # Rows: source frame, xyxy, confidence, class ID, [FastTrack ID, detection row].
    detections: np.ndarray
    native: np.ndarray

    def __post_init__(self):
        r = self.recording
        for rows, width in (
            (self.alignment, 12),
            (self.detections, 7),
            (self.native, 9),
        ):
            if rows.ndim != 2 or rows.shape[1] != width or not np.isfinite(rows).all():
                raise ValueError("Invalid capture rows")
        frames = self.alignment[:, 0]
        if (
            not len(frames)
            or frames[0] % 1
            or frames[0] < 0
            or frames[-1] >= r.frames
            or not np.all(np.diff(frames) == r.stride)
        ):
            raise ValueError("Invalid capture cadence")
        if (
            np.any(self.alignment[:, 1] < 2)
            or np.any(self.alignment[:, 2] < 0)
            or np.any(
                np.abs(np.linalg.det(self.alignment[:, 3:].reshape(-1, 3, 3))) < 1e-10
            )
        ):
            raise ValueError("Invalid registration")
        for rows in (self.detections, self.native):
            if (
                not np.isin(rows[:, 0], frames).all()
                or np.any(np.diff(rows[:, 0]) < 0)
                or np.any(rows[:, 1:3] >= rows[:, 3:5])
                or np.any((rows[:, 5] < 0) | (rows[:, 5] > 1))
                or not np.isin(rows[:, 6], np.arange(len(self.names))).all()
            ):
                raise ValueError("Invalid boxes or frame order")
        self._check_ids(self.native)

    def _check_ids(self, rows):
        ids = rows[:, 7]
        if (
            np.any(ids < 1)
            or np.any(ids % 1)
            or len(np.unique(rows[:, [0, 7]], axis=0)) != len(ids)
        ):
            raise ValueError("Invalid or duplicate track ID")
        source = rows[:, 8]
        if (
            np.any(source % 1)
            or np.any(source < 0)
            or np.any(source >= len(self.detections))
            or len(np.unique(source)) != len(source)
            or not np.array_equal(
                self.detections[source.astype(int)][:, [0, 5]], rows[:, [0, 5]]
            )
        ):
            raise ValueError("Invalid or reused detector index")

    def save(self, path: Path):
        meta = {
            "recording": asdict(self.recording),
            "names": self.names,
            "source": self.provenance,
        }
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                metadata=json.dumps(meta, allow_nan=False),
                alignment=self.alignment,
                detections=self.detections,
                native=self.native,
            )

    @classmethod
    def load(cls, path: Path, recording: Recording):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if meta["recording"] != asdict(recording):
                raise ValueError("Capture does not match the recording profile")
            return cls(
                recording,
                meta["names"],
                meta["source"],
                data["alignment"],
                data["detections"],
                data["native"],
            )

    def tracks(self, method: str) -> pd.DataFrame:
        if method not in TRACKING:
            raise ValueError(f"Unknown tracking method: {method}")
        r = self.recording
        first = self.alignment[0, 0]
        rows = TRACKING[method](self)
        if not len(rows):
            raise ValueError("No confirmed tracks")
        if rows is not self.native:
            if (
                rows.ndim != 2
                or rows.shape[1] != 9
                or not np.isfinite(rows).all()
                or np.any(rows[:, 1:3] >= rows[:, 3:5])
                or not np.isin(rows[:, 6], np.arange(len(self.names))).all()
            ):
                raise ValueError("Invalid tracking method output")
            self._check_ids(rows)
        frame = rows[:, 0].astype(int)
        kind = rows[:, 6].astype(int)
        source = rows[:, 8].astype(int)
        center = (rows[:, 1:3] + rows[:, 3:5]) / 2
        return pd.DataFrame(
            {
                "video": r.video,
                "source_frame": frame,
                "processed_frame": ((frame - first) / r.stride).astype(int) + 1,
                "time_seconds": np.round(
                    frame * r.seconds_per_nominal_second / r.nominal_fps, 3
                ),
                "track_id": rows[:, 7].astype(int),
                "class_id": kind,
                "class_name": np.asarray(self.names)[kind],
                "confidence": rows[:, 5],
                "x1": rows[:, 1],
                "y1": rows[:, 2],
                "x2": rows[:, 3],
                "y2": rows[:, 4],
                "center_x": center[:, 0],
                "center_y": center[:, 1],
                "bottom_x": center[:, 0],
                "bottom_y": rows[:, 4],
                "detection_index": source,
                "detector_class_name": np.asarray(self.names)[
                    self.detections[source, 6].astype(int)
                ],
            }
        ).sort_values(["source_frame", "track_id"], ignore_index=True)


def collect(recording: Recording, samples, provenance: dict) -> Capture:
    """Accept live or frozen detector results in original proposal order."""
    from .. import l1

    tracker = FastTrack()
    alignment, detections, native = [], [], []
    offset = 0
    for f, image, d, h, count, error in samples:
        alignment.append([f, count, error, *h.ravel()])
        detections.append(
            np.column_stack((np.full(len(d), f), d.boxes, d.scores, d.classes))
        )
        tracks = tracker.step(d, image)
        for t, i in zip(tracks, tracker.proposals, strict=True):
            native.append(
                (
                    f,
                    t.x1,
                    t.y1,
                    t.x2,
                    t.y2,
                    t.confidence,
                    t.class_id,
                    t.track_id,
                    offset + i,
                )
            )
        offset += len(d)
    if not alignment:
        raise ValueError("Empty capture")
    names = l1.EDNET_CANONICAL_NAMES
    return Capture(
        recording,
        [names[i] for i in range(len(names))],
        provenance,
        np.array(alignment),
        np.vstack(detections),
        np.array(native).reshape(-1, 9),
    )


def acquire(
    video: Path,
    engine: Path,
    runtime: Path,
    roi: Path,
    recording: Recording,
    start: int,
    samples: int,
) -> Capture:
    r = recording
    if start < 0 or samples < 1 or start + (samples - 1) * r.stride >= r.frames:
        raise ValueError("Sample range outside the recording")
    if video.name != r.video or not video.is_file():
        raise ValueError(f"Expected recording {r.video}")
    sys.path.append(str(runtime.resolve()))
    import tensorrt
    import ultralytics

    from .. import l1

    cv2.setNumThreads(2)
    l1.torch.set_num_threads(2)
    roi_polygons = l1.load_roi_polygons(str(roi), r.video, r.width, r.height)
    if not roi_polygons:
        raise ValueError(f"Missing ROI for {r.video}")
    cap = cv2.VideoCapture(str(video))

    def read(f):
        ok, image = cap.read()
        if not ok or image.shape[:2] != (r.height, r.width):
            raise ValueError(f"Bad source frame {f}")
        return image

    def frames():
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != r.frames or not np.isclose(
            cap.get(cv2.CAP_PROP_FPS), r.nominal_fps / r.seconds_per_nominal_second
        ):
            raise ValueError("Recording length or timebase differs from profile")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, r.reference):
            raise ValueError("Cannot seek to reference")
        registration = Registration(read(r.reference), roi_polygons)
        detector = l1.RoadUserDetector(
            "ednet-trt", str(engine), "0", 1280, LOW, 0.5, 800, False
        )
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Cannot seek to sample window")
        for i in range(samples):
            f = start + i * r.stride
            if i:
                for _ in range(r.stride - 1):
                    if not cap.grab():
                        raise ValueError(f"Cannot advance to frame {f}")
            image = read(f)
            h, count, error = registration.estimate(image, f)
            d = detector.detect(image, "tiled", 1280, 0.2, "ownership", roi_polygons)
            yield f, image, d, h, count, error
            if (i + 1) % 10 == 0 or i + 1 == samples:
                print(f"Captured {i + 1}/{samples} (frame {f})", flush=True)

    try:
        provenance = {
            "engine_sha256": digest(engine),
            "roi_sha256": digest(roi),
            "registration": "background homography; reserved-feature median, native px",
            "video_bytes": video.stat().st_size,
            "opencv": cv2.__version__,
            "torch": l1.torch.__version__,
            "trt": tensorrt.__version__,
            "ultralytics": ultralytics.__version__,
            "gpu": l1.torch.cuda.get_device_name(0),
        }
        return collect(recording, frames(), provenance)
    finally:
        cap.release()
