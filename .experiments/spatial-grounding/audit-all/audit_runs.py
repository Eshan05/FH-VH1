"""Audit runs: run one study per process; see README for inputs."""


def run_audit():
    from pathlib import Path
    import pandas as pd, numpy as np, json

    root = Path(__file__).resolve().parent
    base = root.parents[2] / "artifacts/l3/approach30"
    l3 = pd.read_csv(base / "kinematics.csv")
    l4 = pd.read_csv(root.parent / "rider-flow/tracks.csv")
    marks = json.loads((root / "marks.json").read_text())
    rows = []
    for start, objects in marks.items():
        for obj, points in objects.items():
            cls = obj.split("-")[0]
            radius = {"person": 7, "motorcycle": 10, "bus": 35, "auto": 14}.get(cls, 17)
            for i, p in enumerate(points):
                if not p:
                    continue
                f = int(start) + 72 * i
                x, y = p if i == 1 else [p[0] / 0.7, (p[1] - 504 * (i == 2)) / 0.7]
                for stage, data in [("L3", l3), ("L4", l4)]:
                    g = data[data.source_frame == f]
                    d = np.hypot(g.center_x / 3 - x, g.center_y / 3 - y)
                    near = g.loc[d[d <= radius].sort_values().index]
                    a = near.iloc[0] if len(near) else None
                    rows.append(
                        [
                            stage,
                            start,
                            obj,
                            f,
                            x,
                            y,
                            len(near),
                            a.track_id if a is not None else 0,
                            a.class_name if a is not None else "miss",
                            round(d.min(), 2),
                        ]
                    )
    audit = pd.DataFrame(
        rows,
        columns=[
            "stage",
            "clip",
            "target",
            "frame",
            "x",
            "y",
            "nearby",
            "id",
            "label",
            "distance",
        ],
    )
    audit.to_csv(root / "checks.csv", index=False)
    for (start, obj), a in audit.groupby(["clip", "target"]):
        print(
            start,
            obj,
            *[
                " ".join(str(t.id) + t.label[:3] for t in a[a.stage == s].itertuples())
                for s in ("L3", "L4")
            ],
        )
    print("shared", audit[audit.id != 0].duplicated(["stage", "frame", "id"]).sum())
    bus = l4[l4.track_id.isin([80, 82, 278])]
    print("bus", bus.groupby("source_frame").size().value_counts())
    for col in ["lane", "queue_candidate", "link"]:
        g = bus[bus[col] if col == "queue_candidate" else bus[col].notna()]
        print(col, len(g), len(g) - g.source_frame.nunique())
    print(
        bus.pivot_table(
            index="source_frame", columns="track_id", values="lane", aggfunc="first"
        ).value_counts(dropna=False)
    )
    print("facade", len(l4[l4.track_id.isin([177, 245, 265, 313])]))
    stats = []
    for name, d in [("L3", l3), ("L4", l4)]:
        for c, g in d.groupby("class_name"):
            stats.append(
                [
                    name,
                    c,
                    len(g),
                    g.track_id.nunique(),
                    g.speed_kmh.notna().sum(),
                    g.speed_kmh.max(),
                    g.get("link", pd.Series(dtype=str)).count(),
                ]
            )
    pd.DataFrame(
        stats,
        columns=["stage", "class", "rows", "ids", "speed_rows", "max_speed", "linked"],
    ).to_csv(root / "classes.csv", index=False)


def run_frames():
    from pathlib import Path
    import cv2

    root = Path(__file__).resolve().parent
    cap = cv2.VideoCapture(
        str(root.parents[2] / "artifacts/originals/Intersection_Merged.MP4")
    )
    for start in (9890, 10190, 10580):
        cap.set(1, start)
        for i in range(25):
            if i:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            if i in (0, 12, 24):
                cv2.imwrite(
                    str(root / f"{start}_{i}.jpg"),
                    cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA),
                    [1, 96],
                )
    cap.release()


def run_rare():
    import cv2, numpy as np, pandas as pd
    from pathlib import Path

    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    d = pd.read_csv(repo / "artifacts/l3/approach30/kinematics.csv")
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    marks = []
    for c in ["bicycle", "tricycle", "bus", "truck"]:
        for tid, g in d[d.class_name == c].groupby("track_id"):
            marks.append(g.iloc[len(g) // 2])
    imgs = {}
    cap.set(1, 9890)
    for f, g in pd.DataFrame(marks).groupby("source_frame"):
        while cap.get(1) < f:
            assert cap.grab()
        ok, im = cap.read()
        assert ok
        for p in g.itertuples():
            w = max(100, int(1.45 * max(p.x2 - p.x1, p.y2 - p.y1)))
            a = cv2.resize(
                cv2.getRectSubPix(im, (w, w), (p.center_x, p.center_y)), (164, 164)
            )
            cv2.rectangle(a, (0, 0), (164, 20), (0, 0, 0), -1)
            cv2.putText(
                a,
                f"{p.class_name} {p.track_id}",
                (3, 16),
                0,
                0.52,
                (255, 255, 255),
                1,
                16,
            )
            imgs[p.track_id] = a
    cap.release()
    a = [imgs[p.track_id] for p in marks]
    a += [np.zeros_like(a[0])] * (-len(a) % 6)
    cv2.imwrite(
        str(root / "rare.jpg"),
        np.vstack([np.hstack(a[i : i + 6]) for i in range(0, len(a), 6)]),
    )


def run_video():
    from pathlib import Path
    import cv2, numpy as np, pandas as pd, subprocess

    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    l3 = pd.read_csv(repo / "artifacts/l3/approach30/kinematics.csv")
    l4 = pd.read_csv(root.parent / "rider-flow/tracks.csv")
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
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
            "1440x660",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "review.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    ink = (22, 18, 16)
    white = (245, 245, 245)
    gold = (50, 192, 255)
    cyan = (219, 234, 47)

    def label(a, x, y, msg, c=white):
        cv2.putText(a, msg, (x, y), 0, 0.79, c, 2, 16)

    samples = []
    try:
        for start, title in [
            (9890, "Overlapping IDs"),
            (10190, "Same ID, changing class"),
            (10580, "South exit"),
        ]:
            cap.set(1, start)
            for i in range(25):
                if i:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                f = start + 6 * i
                a = np.full((660, 1440, 3), ink, np.uint8)
                a[60:600, :960] = cv2.resize(
                    im, (960, 540), interpolation=cv2.INTER_AREA
                )
                frame = l4[l4.source_frame == f]
                boxes = l3[(l3.source_frame == f) & l3.track_id.isin(frame.track_id)]
                for p in frame.itertuples():
                    cv2.circle(
                        a,
                        (round(p.center_x / 4), 60 + round(p.center_y / 4)),
                        4,
                        ink,
                        -1,
                        16,
                    )
                    cv2.circle(
                        a,
                        (round(p.center_x / 4), 60 + round(p.center_y / 4)),
                        3,
                        cyan,
                        -1,
                        16,
                    )
                if start == 9890:
                    focus = boxes[boxes.track_id.isin([80, 82, 278])]
                elif start == 10190:
                    focus = boxes[boxes.track_id == 121]
                else:
                    x, y = (
                        np.interp(i, [0, 12, 24], [766, 846, 934]),
                        np.interp(i, [0, 12, 24], [481, 540, 617]),
                    )
                    focus = boxes[
                        np.hypot(boxes.center_x / 3 - x, boxes.center_y / 3 - y) < 25
                    ]
                    samples.append(
                        (
                            i,
                            cv2.getRectSubPix(im, (240, 180), (x * 3, y * 3)),
                            len(focus),
                        )
                    )
                if start != 10580:
                    route = (
                        l4[l4.track_id.isin([80, 82, 278] if start == 9890 else [121])]
                        .groupby("source_frame")[["center_x", "center_y"]]
                        .mean()
                    )
                    x, y = [
                        np.interp(f, route.index, route[c]) / 3 for c in route.columns
                    ]
                cx, cy = (
                    np.clip(round(x * 3), 240, 3600),
                    np.clip(round(y * 3), 270, 1890),
                )
                tile = a[60:600, 960:]
                tile[:] = im[cy - 270 : cy + 270, cx - 240 : cx + 240]
                cv2.rectangle(
                    a,
                    ((cx - 240) // 4, 60 + (cy - 270) // 4),
                    ((cx + 240) // 4, 60 + (cy + 270) // 4),
                    gold,
                    2,
                )
                for j, p in enumerate(focus.itertuples()):
                    cv2.rectangle(
                        tile,
                        (round(p.x1) - cx + 240, round(p.y1) - cy + 270),
                        (round(p.x2) - cx + 240, round(p.y2) - cy + 270),
                        [gold, cyan][j % 2],
                        3,
                    )
                label(a, 20, 39, "L4 observations    /    Baner Road")
                label(a, 980, 39, title)
                label(a, 20, 640, f"{f * 1001 / 30000:.1f} s     /     Frame {f}")
                label(
                    a,
                    980,
                    640,
                    "    ".join(
                        f"{p.class_name} #{p.track_id}" for p in focus.itertuples()
                    )
                    or "No nearby vehicle ID",
                    gold,
                )
                ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0
    print("nearby counts", [n for i, im, n in samples])
    cv2.imwrite(
        str(root / "south.jpg"),
        np.vstack(
            [
                np.hstack(
                    [cv2.resize(im, (160, 120)) for i, im, n in samples[k : k + 5]]
                )
                for k in range(0, 25, 5)
            ]
        ),
    )


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "audit": run_audit,
        "frames": run_frames,
        "rare": run_rare,
        "video": run_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
