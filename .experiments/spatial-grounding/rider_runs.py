"""Rider runs: run one study per process; see README for inputs."""


def run_rider_eval():
    from pathlib import Path
    import pandas as pd
    import numpy as np

    root = Path(__file__).resolve().parent
    out = root / "rider-flow"
    base = root / "margin-flow"
    old = pd.read_csv(base / "tracks.csv")
    new = pd.read_csv(out / "tracks.csv")
    idx = ["source_frame", "track_id"]
    xy = pd.read_csv(root.parents[1] / "artifacts/l3/approach30/kinematics.csv")[
        idx + ["center_x", "center_y"]
    ]
    pd.testing.assert_frame_equal(
        old[old.class_name != "motorcycle"].reset_index(drop=True),
        new.loc[new.class_name != "motorcycle", old.columns].reset_index(drop=True),
    )
    assert (base / "slow-groups.csv").read_bytes() == (
        out / "slow-groups.csv"
    ).read_bytes()
    old = old.merge(xy, on=idx, validate="1:1")
    # Reviewed sequential crops at x=690 in gate-review.jpg. Index relative to each window.
    truth = {
        9890: [("W", 4), ("W", 9), ("W", 16), ("W", 18)],
        10040: [("W", 4), ("W", 8), ("W", 14), ("W", 20)],
        10190: [("W", 8), ("W", 13), ("E", 20)],
        10340: [("E", 1), ("E", 7), ("W", 11), ("E", 12), ("W", 20)],
        10490: [("E", 10), ("E", 19), ("W", 21)],
        10640: [("E", 2), ("E", 8)],
    }

    def events(data):
        events = []
        for tid, g in data.sort_values("source_frame").groupby("track_id"):
            for p, q in zip(g.itertuples(), g.iloc[1:].itertuples()):
                if q.source_frame - p.source_frame > 18:
                    continue
                if (p.center_x < 690) == (q.center_x < 690):
                    continue
                ratio = (690 - p.center_x) / (q.center_x - p.center_x)
                if p.center_y + ratio * (q.center_y - p.center_y) < 1400:
                    continue
                frame = p.source_frame + ratio * (q.source_frame - p.source_frame)
                direction = "W" if q.center_x > p.center_x else "E"
                events.append(
                    [
                        frame,
                        tid,
                        direction,
                        q.link,
                        q.route,
                        q.source_frame - p.source_frame,
                    ]
                )
        return pd.DataFrame(
            events, columns=["frame", "track", "direction", "link", "route", "step"]
        ).sort_values("frame")

    marks = pd.read_csv(base / "positions.csv")
    rows = []
    for name, data in [("before", old), ("after", new)]:
        d = data[data.class_name == "motorcycle"]
        routes = pd.read_csv((base if name == "before" else out) / "routes.csv")
        assert not routes.track_id.duplicated().any()
        print(
            name,
            len(d),
            "motorcycle samples;",
            d.track_id.nunique(),
            "IDs;",
            d.link.notna().sum(),
            "linked;",
            len(routes),
            "all routes",
        )
        print(routes[routes.track_id.isin(d.track_id)].route.value_counts().to_dict())
        e = events(d)
        e.to_csv(out / (name + "-gate.csv"), index=False)
        print("30s gate", e.direction.value_counts().to_dict())
        for start, refs in truth.items():
            window = e[(e.frame >= start) & (e.frame < start + 150)]
            claimed = set()
            for direction, i in refs:
                delta = ((window.frame - start) / 6 - i).abs()
                ok = window[
                    (window.direction == direction)
                    & (delta <= 1.5)
                    & ~window.index.isin(claimed)
                ]
                if len(ok):
                    claimed.add(delta.loc[ok.index].idxmin())
            print(
                start,
                "matched",
                len(claimed),
                "of",
                len(refs),
                "extra",
                len(window) - len(claimed),
            )
            print(window.round(1).to_string(index=False))
        for p in marks[marks.actual == "unmatched"].itertuples():
            g = d[d.source_frame == p.frame]
            dist = np.hypot(g.center_x / 3 - p.x, g.center_y / 3 - p.y)
            hit = g.loc[dist.idxmin()] if len(g) and dist.min() < 13 else None
            rows.append(
                [
                    name,
                    p.frame,
                    p.x,
                    p.y,
                    p.expected,
                    *(
                        [hit.track_id, hit.link, hit.position]
                        if hit is not None
                        else [None] * 3
                    ),
                ]
            )
    audit = pd.DataFrame(
        rows,
        columns=["run", "frame", "x", "y", "expected", "track", "link", "position"],
    )
    audit.to_csv(out / "misses.csv", index=False)
    print(audit.tail().to_string(index=False))


def run_rider_inputs():
    from pathlib import Path
    import sys, json
    import cv2

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / ".experiments/ednet-tensorrt-cpp/python-packages"))
    from video_intelligence import l1
    import numpy as np

    out = root / "rider-cache"
    out.mkdir(exist_ok=True)

    class Replay(l1.RoadUserDetector):
        def __init__(self):
            self.nms_iou = 0.5
            self.max_detections = 800
            self._roi_mask_key = None

        def _infer(self, im):
            x, y, b, s, c = next(self.it)
            assert im.ctypes.data - frame.ctypes.data == y * frame.strides[0] + 3 * x
            return l1.DetectionSet(
                np.array(b, np.float32).reshape(-1, 4),
                np.array(s, np.float32),
                np.array(c, np.int32),
            )

    polygons = l1.load_roi_polygons(
        str(repo / "configs/l1_rois.json"), "Intersection_Merged.MP4", 3840, 2160
    )
    net = Replay()
    frame = np.zeros((2160, 3840, 3), np.uint8)

    def save(d, f):
        mask = d.classes == 3
        np.save(
            out / f"{f}.npy",
            np.column_stack(
                ((d.boxes[mask, :2] + d.boxes[mask, 2:]) / 2, d.scores[mask])
            ),
        )

    for p in sorted((root.parent / "tracking/merge/Intersection330").glob("*.json")):
        record = json.loads(p.read_text())
        net.it = iter(record["raw"])
        save(
            net.detect(frame, "tiled", 1280, 0.2, "ownership", polygons),
            record["source"],
        )
    todo = [f for f in range(9890, 10790, 6) if not (out / f"{f}.npy").exists()]
    if not todo:
        sys.exit()
    net = l1.RoadUserDetector(
        "ednet-trt",
        str(
            repo
            / ".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine"
        ),
        "0",
        1280,
        0.15,
        0.5,
        800,
        False,
    )
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cap.set(1, todo[0])
    for f in todo:
        while int(cap.get(1)) < f:
            assert cap.grab()
        assert round(cap.get(1)) == f
        ok, frame = cap.read()
        assert ok
        save(net.detect(frame, "tiled", 1280, 0.2, "ownership", polygons), f)
        if (f - 9890) % 150 == 0:
            print(f, flush=True)
    cap.release()


def run_rider_video():
    from pathlib import Path
    import cv2, subprocess
    import pandas as pd
    import numpy as np

    root = Path(__file__).resolve().parent
    out = root / "rider-flow"
    old = pd.read_csv(root.parents[1] / "artifacts/l3/approach30/kinematics.csv")
    new = pd.read_csv(out / "tracks.csv")
    tables = [
        old[old.kinematics_valid & old.class_name.eq("motorcycle")],
        new[new.class_name.eq("motorcycle")],
    ]
    events = [pd.read_csv(out / (n + "-gate.csv")) for n in ["before", "after"]]
    ink = (25, 21, 18)
    white = (246, 246, 246)

    def text(a, s, x, y, c=white):
        cv2.putText(a, s, (x, y), 0, 0.8, c, 2, 16)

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
            "1600x744",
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
            str(out / "crossings.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in (10340, 10580):
            for f in range(start, start + 150, 6):
                a = np.full((744, 1600, 3), ink, np.uint8)
                crop = cv2.resize(
                    cv2.imread(str(root / "small" / f"{f}.jpg")),
                    (800, 600),
                    interpolation=cv2.INTER_AREA,
                )
                for j, d in enumerate(tables):
                    color = (50, 192, 255) if not j else (197, 239, 62)
                    left = j * 800
                    text(
                        a,
                        ["Original L4", "Motion + gap repair"][j],
                        left + 22,
                        43,
                        color,
                    )
                    v = a[66:666, left : left + 800]
                    v[:] = crop
                    gate = events[j]
                    passed = gate[gate.frame.between(start, f)]
                    text(a, f"{len(passed)} crossings", left + 598, 43)
                    for y in range(125, 600, 18):
                        cv2.line(v, (431, y), (431, y + 10), ink, 5, 16)
                        cv2.line(v, (431, y), (431, y + 10), white, 2, 16)
                    for r in d[d.source_frame == f].itertuples():
                        x, y = (
                            round(r.center_x * 0.625),
                            round((r.center_y - 1200) * 0.625),
                        )
                        if not (0 <= x < 800 and 0 <= y < 600):
                            continue
                        for c, w in [(ink, 5), (color, 2)]:
                            cv2.circle(v, (x, y), 17, c, w, 16)
                            cv2.putText(
                                v,
                                str(r.track_id % 10000),
                                (min(x + 18, 744), max(y - 13, 22)),
                                0,
                                0.61,
                                c,
                                w,
                                16,
                            )
                    text(
                        a,
                        f"Left: {sum(passed.direction == 'E')}     Right: {sum(passed.direction == 'W')}",
                        left + 22,
                        715,
                    )
                    text(a, f"{f * 1001 / 30000:.1f} s", left + 635, 715)
                a[66:666, 798:802] = ink
                ff.stdin.write(a.tobytes())
    finally:
        ff.stdin.close()
        assert ff.wait() == 0


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "rider_eval": run_rider_eval,
        "rider_inputs": run_rider_inputs,
        "rider_video": run_rider_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
