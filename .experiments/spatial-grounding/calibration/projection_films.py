"""Projection films: run one study per process; see README for inputs."""


def run_fleet_video():
    from scene import capfile, pd, cv2, np, root
    import subprocess

    d = (
        pd.read_csv(root / "approach30_fleet.csv")
        .query("prior=='base'")
        .merge(
            pd.read_csv(root / "approach30_anchors.csv"),
            left_on=["run", "frame"],
            right_on=["run", "source_frame"],
        )
    )
    s = d.groupby("run").agg(
        depth=("depth", "median"), speed=("speed", "median"), n=("frame", "size")
    )
    choices = s[(s.n >= 25) & (s.speed > 2)].sort_values("depth")
    print(choices)
    ids = choices.index[[0, len(choices) // 2, -1]]
    assert len(set(ids)) == 3
    cap = cv2.VideoCapture(str(capfile))
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "960x540",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "fleet.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for idx in ids:
            g = d[d.run == idx].sort_values("frame")
            start = int(g.frame.iloc[len(g) // 2]) - 42
            cap.set(1, start)
            for i in range(15):
                if i:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                hit = g[g.frame == start + i * 6]
                if not len(hit):
                    continue
                r = hit.iloc[0]
                mid = np.array([(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2])
                x, y = np.clip(
                    np.rint(mid - [320, 150]).astype(int), [0, 0], [3200, 1860]
                )
                out = np.full((540, 960, 3), 20, np.uint8)
                view = out[50:500]
                view[:] = cv2.resize(im[y : y + 300, x : x + 640], (960, 450))
                for j, (size, color, label) in enumerate(
                    [
                        (
                            [r.width_px, r.height_px],
                            (45, 197, 255),
                            "Projected 4.1 m cuboid",
                        ),
                        (
                            [r.x2 - r.x1, r.y2 - r.y1],
                            (216, 244, 46),
                            "Observed detection",
                        ),
                    ]
                ):
                    a, b = np.rint(
                        (mid - [x, y] + np.array([[-0.5], [0.5]]) * size) * 1.5
                    ).astype(int)
                    cv2.rectangle(view, a, b, (0, 0, 0), 4, 16)
                    cv2.rectangle(view, a, b, color, 2, 16)
                    cv2.putText(out, label, (20 + 480 * j, 34), 0, 0.8, color, 2, 16)
                cv2.putText(
                    out,
                    f"Track {int(r.track)}    /    {r.time:.1f} s    /    Box ratio {r.factor:.2f}x    /    Not a speed correction",
                    (18, 526),
                    0,
                    0.65,
                    (245, 245, 245),
                    1,
                    16,
                )
                ff.stdin.write(out.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_geo_video():
    """Round-trip the exported road-fit GeoJSON against the stored camera and frame transforms."""
    from collections import defaultdict
    import json
    import subprocess
    from register import root, repo, transform, en, np, pd, cv2, capfile, pair, side
    from mapview import roads, C

    cv2.setNumThreads(3)
    doc = json.loads((root / "road-fit.geojson").read_text())
    meta = doc["calibration"]
    T = np.array(meta["pixel_to_local_en"])
    inv = np.linalg.inv(T)
    by_frame = defaultdict(list)
    all_xy = []
    for g in doc["features"]:
        m = g["properties"]
        line = np.array(g["geometry"]["coordinates"]).reshape(-1, 2)
        xy = en(line)
        all_xy.extend(xy)
        frames = range(m["first_frame"], m["last_frame"] + 1, m["stride"])
        assert len(line) == len(frames)
        for i, f in enumerate(frames):
            by_frame[f].append((m["track"], xy[max(0, i - 10) : i + 1]))

    mat = {
        int(r[0]): r[1:].reshape(3, 3)
        for r in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mat[meta["reference_frame"]] = np.eye(3)
    expected = pd.read_csv(root.parent / "class-flow/tracks.csv").set_index(
        ["source_frame", "track_id"]
    )
    assert len(expected) == sum(map(len, by_frame.values()))
    assert (
        expected.index.is_unique
        and expected.index.isin(
            [(f, i) for f, g in by_frame.items() for i, _ in g]
        ).all()
    )

    # Camera-oriented metric plane: rotation and uniform scale only, no perspective stretch.
    width, height = 832, 468
    left, right = transform(T, [[0, 1080], [3840, 1080]])
    axis = (right - left) / np.linalg.norm(right - left)
    rot = np.array([axis, [axis[1], -axis[0]]])
    plane = np.array(all_xy) @ rot.T
    scale = np.min(([width, height] - np.array([36, 38])) / np.ptp(plane, axis=0))
    center = (plane.min(0) + plane.max(0)) / 2

    def pixel(xy):
        return np.rint((xy @ rot.T - center) * scale + [width / 2, height / 2]).astype(
            np.int32
        )

    def text(im, s, x, y, size=0.72, color=(242, 246, 246)):
        cv2.putText(im, s, (x, y), 0, size, color, 2, 16)

    base = np.full((height, width, 3), (34, 30, 28), np.uint8)
    for pts, kind in roads.values():
        if kind in ("residential", "service", "unclassified", "tertiary", "primary"):
            world = transform(np.linalg.inv(C), pts)
            cv2.polylines(base, [pixel(world)], False, (53, 49, 47), 2, 16)
    for _, _, line in pair + [side]:
        cv2.polylines(base, [pixel(line)], False, (113, 110, 102), 3, 16)
    arrow = rot @ np.array([0, 1])
    cv2.arrowedLine(
        base,
        (768, 78),
        tuple(np.rint([768, 78] + arrow * 36).astype(int)),
        (180, 184, 184),
        2,
        16,
        tipLength=0.3,
    )
    text(base, "N", 760, 35, 0.61)
    palette = [
        (204, 242, 66),
        (46, 197, 253),
        (247, 169, 206),
        (130, 241, 168),
        (90, 132, 255),
        (251, 207, 117),
    ]

    def annotate(image, points, color, r):
        pts = np.int32(points)
        if len(pts) > 1:
            cv2.polylines(image, [pts], False, (28, 20, 15), 4, 16)
            cv2.polylines(image, [pts], False, color, 2, 16)
        cv2.circle(image, pts[-1], r + 2, (20, 15, 10), -1, 16)
        cv2.circle(image, pts[-1], r, color, -1, 16)

    path = root / "road-replay.mp4"
    if path.exists():
        raise FileExistsError(path)
    cap = cv2.VideoCapture(str(capfile))
    cap.set(1, min(by_frame))
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1664x600",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    errors = []
    try:
        prev = min(by_frame) - 1
        for f in sorted(by_frame):
            for _ in range(prev + 1, f):
                assert cap.grab()
            ok, im = cap.read()
            if not ok:
                raise IOError("Missing frame")
            prev = f
            panel = np.full((600, 1664, 3), (22, 19, 17), np.uint8)
            a, b = panel[68:536, :width], panel[68:536, width:]
            a[:] = cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
            a[:51, :180] = 20
            b[:] = base
            to_raw = np.linalg.inv(mat[f]) @ inv
            for i, trail in by_frame[f]:
                color = palette[int(i) % len(palette)]
                raw = transform(to_raw, trail)
                row = expected.loc[(f, i)]
                errors.append(np.linalg.norm(raw[-1] - [row.center_x, row.center_y]))
                annotate(a, np.rint(raw * width / 3840), color, 3)
                annotate(b, pixel(trail), color, 4)
            text(
                panel,
                f"Intersection   /   {f * 1001 / 30000:.1f} s    /    {len(by_frame[f])} tracks",
                26,
                45,
                0.94,
            )
            text(
                panel,
                "Baner Road    /    Experimental projection",
                width + 19,
                45,
                0.94,
            )
            text(
                panel,
                "Matching colours   /   2 s trails   /   No road snapping",
                26,
                577,
                0.79,
            )
            text(
                panel,
                "Road centrelines: OpenStreetMap contributors",
                width + 19,
                577,
                0.79,
            )
            proc.stdin.write(panel.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        assert proc.wait() == 0
    print(
        "4K pixel centre differences vs input:",
        len(errors),
        np.percentile(errors, [50, 95, 99, 100]),
    )


def run_height_video():
    from terrain_fit import projection, fit_height, pose, pair, side, transform, np, root
    from scene import capfile, repo, cv2
    import subprocess

    mats = {
        int(r[0]): r[1:].reshape(3, 3)
        for r in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mats[9890] = np.eye(3)
    cap = cv2.VideoCapture(str(capfile))
    cap.set(1, 9890)
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x468",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "height.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    heights = [pose.relative_altitude_m, fit_height(2560, 0, 0)]
    try:
        for i in range(40):
            if i:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            frame = np.full((468, 1280, 3), 20, np.uint8)
            for j, h in enumerate(heights):
                v = frame[54:414, 640 * j : 640 * (j + 1)]
                v[:] = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
                v[:43, :170] = 20
                mat = (
                    np.linalg.inv(mats[9890 + i * 6])
                    @ projection(2560, h)[:, [0, 1, 3]]
                )
                color = [(50, 191, 250), (207, 250, 70)][j]
                for _, _, line in pair + [side]:
                    for a, b in zip(line, line[1:]):
                        if np.any(np.column_stack(([a, b], np.ones(2))) @ mat[2] <= 0):
                            continue
                        points = np.int32(transform(mat, [a, b]) / 6)
                        for w, c in [(4, (0, 0, 0)), (2, color)]:
                            cv2.line(v, *points, c, w, 16)
                cv2.putText(
                    frame,
                    ("Relative altitude" if not j else "Main road fit")
                    + f"   /   {h:.1f} m",
                    (640 * j + 18, 37),
                    0,
                    0.92,
                    color,
                    2,
                    16,
                )
            cv2.putText(
                frame,
                "OpenStreetMap contributors   /   Fixed GPS, heading and focal length",
                (18, 451),
                0,
                0.8,
                (230, 230, 230),
                1,
                16,
            )
            ff.stdin.write(frame.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_vector_video():
    from terrain_fit import profile, pd, np, root, pair, transform
    from scene import cv2, capfile, repo, H
    import subprocess

    df = pd.read_csv(root / "vector_sections.csv")
    scales = df.groupby(["scale", "arm"]).mismatch.median().unstack().idxmin()
    mats = {
        int(r[0]): r[1:].reshape(3, 3)
        for r in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mats[9890] = np.eye(3)
    cap = cv2.VideoCapture(str(capfile))
    cap.set(1, 9890)
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "960x640",
            "-r",
            "10000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "vector.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(90):
            if i:
                for _ in range(2):
                    assert cap.grab()
            ok, frame = cap.read()
            assert ok
            out = np.full((640, 960, 3), 20, np.uint8)
            view = out[50:590]
            view[:] = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            for j, (label, s, color) in enumerate(
                [
                    ("Original", 1.0, (40, 209, 255)),
                    (
                        scales.index[i // 45] + " fit",
                        scales.iloc[i // 45],
                        (215, 248, 42),
                    ),
                ]
            ):
                h = np.linalg.inv(profile(s)[0] @ H @ mats[9890 + 3 * i])
                for _, _, line in pair:
                    pts = np.int32(transform(h, line) / 4)
                    cv2.polylines(view, [pts], False, (10, 10, 10), 5, 16)
                    cv2.polylines(view, [pts], False, color, 2, 16)
                cv2.putText(
                    out, f"{label}: {s:.2f}x", (24 + j * 424, 34), 0, 0.83, color, 2, 16
                )
            cv2.putText(
                out,
                "Carriageway centrelines  /  OpenStreetMap contributors",
                (22, 622),
                0,
                0.68,
                (220, 220, 220),
                1,
                16,
            )
            ff.stdin.write(out.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "fleet_video": run_fleet_video,
        "geo_video": run_geo_video,
        "height_video": run_height_video,
        "vector_video": run_vector_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
