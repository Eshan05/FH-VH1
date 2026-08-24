"""Class runs: run one study per process; see README for inputs."""


def run_class_eval():
    from pathlib import Path
    import json, pandas as pd
    from track_classes import classify

    root = Path(__file__).resolve().parent
    out = root / "class-flow"
    ref = json.loads((out / "reference.json").read_text())
    before = pd.read_csv(root / "bus-flow/tracks.csv")
    after = pd.read_csv(out / "tracks.csv")
    keys = ["track_id", "source_frame"]
    pd.testing.assert_frame_equal(
        before.drop(columns=["class_name", "slow", "queue_candidate"]),
        after[before.columns].drop(columns=["class_name", "slow", "queue_candidate"]),
    )
    assert after.class_raw.equals(before.class_name)
    assert after.groupby("track_id").class_name.nunique().max() == 1
    print("queue rows", before.queue_candidate.sum(), after.queue_candidate.sum())
    print(
        "changed IDs",
        after.loc[before.queue_candidate != after.queue_candidate, "track_id"].unique(),
    )
    print(
        "switches",
        before.groupby("track_id")
        .class_name.apply(lambda s: s.ne(s.shift()).sum() - 1)
        .sum(),
    )
    for scene in ref:
        if scene == "Baner":
            decisions = pd.read_csv(out / "decisions.csv")
        else:
            d = pd.read_csv(
                root.parents[1] / f"artifacts/pybench/trt{scene}120/tracks.csv"
            )
            decisions = classify(
                d[d.class_name.isin(["car", "van", "truck", "bus", "tricycle"])]
            )
        decisions["visual"] = decisions.track_id.astype(str).map(ref[scene])
        decisions.to_csv(out / f"{scene}-audit.csv", index=False)
        review = decisions[decisions.visual.notna() & decisions.visual.ne("unclear")]
        print(
            scene,
            len(decisions),
            decisions.decision.value_counts().to_dict(),
            len(review),
            "reviewable",
        )
        for col in ["majority", "decision"]:
            print(
                col,
                "right",
                sum(review[col] == review.visual),
                "wrong",
                sum((review[col] != review.visual) & (review[col] != "unresolved")),
            )
        if scene != "Baner":
            print(
                decisions[decisions.decision != "unresolved"][
                    ["track_id", "decision", "visual"]
                ]
            )


def run_class_hold():
    from pathlib import Path
    import cv2, numpy as np, pandas as pd

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    import sys

    scene = sys.argv[1]
    d = pd.read_csv(repo / f"artifacts/pybench/trt{scene}120/tracks.csv")
    d = d[d.class_name.isin(["car", "van", "truck", "bus", "tricycle"])]
    marks = []
    for i, g in d.groupby("track_id"):
        if g.class_name.nunique() > 1 and len(g) >= 5:
            marks.append(g.iloc[len(g) // 2])
    cap = cv2.VideoCapture(str(repo / f"artifacts/originals/{scene}_Merged.MP4"))
    cap.set(1, int(d.source_frame.min()))
    imgs = []
    for f, g in pd.DataFrame(marks).groupby("source_frame"):
        while cap.get(1) < f:
            assert cap.grab()
        ok, im = cap.read()
        assert ok
        for p in g.itertuples():
            w = int(max(p.x2 - p.x1, p.y2 - p.y1) * 1.25)
            patch = cv2.resize(
                cv2.getRectSubPix(im, (w, w), (p.center_x, p.center_y)), (164, 164)
            )
            cv2.putText(patch, str(p.track_id), (4, 21), 0, 0.65, (0, 240, 255), 2, 16)
            imgs.append(patch)
    cap.release()
    imgs += [np.zeros_like(imgs[0])] * (-len(imgs) % 6)
    cv2.imwrite(
        str(root / f"class-flow/{scene}.jpg"),
        np.vstack([np.hstack(imgs[i : i + 6]) for i in range(0, len(imgs), 6)]),
    )


def run_class_video():
    from pathlib import Path
    import numpy as np, pandas as pd, cv2, subprocess

    root = Path(__file__).resolve().parent
    out = root / "class-flow"
    cap = cv2.VideoCapture(
        str(root.parents[1] / "artifacts/originals/Intersection_Merged.MP4")
    )
    d = pd.read_csv(out / "tracks.csv")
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
            "1200x580",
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
            str(out / "labels.mp4"),
        ],
        stdin=subprocess.PIPE,
    )

    def text(a, s, x, y, color=(242, 242, 242)):
        cv2.putText(a, s, (x, y), 0, 0.83, color, 2, 16)

    try:
        for start, ids in [
            (9980, [136, 121]),
            (10250, [121, 256]),
            (10640, [328, 367]),
        ]:
            cap.set(1, start)
            for i in range(25):
                if i:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                f = start + 6 * i
                a = np.full((580, 1200, 3), (25, 20, 16), np.uint8)
                for j, tid in enumerate(ids):
                    g = d[d.track_id == tid]
                    b = g[g.source_frame == f]
                    x = j * 600
                    text(
                        a, f"Track {tid}     /     {f * 1001 / 30000:.1f} s", x + 22, 40
                    )
                    cx, cy = [
                        round(np.interp(f, g.source_frame, g[col]))
                        for col in ["center_x", "center_y"]
                    ]
                    left = min(3540, max(0, cx - 150))
                    top = min(1960, max(0, cy - 100))
                    a[60:460, x : x + 600] = cv2.resize(
                        im[top : top + 200, left : left + 300], (600, 400)
                    )
                    if b.empty:
                        text(a, "No observation", x + 22, 507)
                        continue
                    p = b.iloc[0]
                    text(a, "Original:  " + p.class_raw, x + 22, 503, (45, 194, 255))
                    text(
                        a,
                        "Track:      " + p.class_name,
                        x + 22,
                        551,
                        (204, 233, 62)
                        if p.class_status == "resolved"
                        else (215, 188, 244),
                    )
                a[60:460, 598:602] = 0
                ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_class_views():
    from pathlib import Path
    import cv2, pandas as pd, numpy as np

    root = Path(__file__).resolve().parent
    out = root / "class-flow"
    out.mkdir(exist_ok=True)
    d = pd.read_csv(root / "bus-flow/tracks.csv")
    idx = ["track_id", "source_frame"]
    l3 = pd.read_csv(root.parents[1] / "artifacts/l3/approach30/kinematics.csv")
    d = (
        d[d.groupby("track_id").class_name.transform("nunique") > 1]
        .merge(l3[idx + ["x1", "x2", "y1", "y2", "confidence"]], on=idx)
        .sort_values(idx)
    )
    d.to_csv(out / "changing.csv", index=False)
    cap = cv2.VideoCapture(
        str(root.parents[1] / "artifacts/originals/Intersection_Merged.MP4")
    )
    cap.set(1, 9890)
    views = {}
    for f, g in d.groupby("source_frame"):
        while cap.get(1) < f:
            assert cap.grab()
        ok, im = cap.read()
        assert ok
        for r in g.itertuples():
            w = int(max(r.x2 - r.x1, r.y2 - r.y1) * 1.15)
            patch = cv2.getRectSubPix(im, (w, w), (r.center_x, r.center_y))
            views[r.track_id, f] = cv2.resize(patch, (126, 126))
    rows = []
    for i, g in d.groupby("track_id"):
        row = np.hstack(
            [
                views[i, p.source_frame]
                for p in g.iloc[np.linspace(0, len(g) - 1, 5).astype(int)].itertuples()
            ]
        )
        cv2.putText(row, str(i), (4, 22), 0, 0.68, (0, 220, 255), 2, 16)
        rows.append(row)
    cap.release()
    cv2.imwrite(
        str(out / "views.jpg"),
        np.hstack(
            [np.vstack(rows[:10]), np.vstack(rows[10:] + [np.zeros_like(rows[0])])]
        ),
    )


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "class_eval": run_class_eval,
        "class_hold": run_class_hold,
        "class_video": run_class_video,
        "class_views": run_class_views,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
