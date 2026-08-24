"""Small runs: run one study per process; see README for inputs."""


def run_small_check():
    import json, math
    from pathlib import Path
    import pandas as pd

    marks = pd.read_csv("margin-flow/positions.csv")
    for p in marks[marks.actual == "unmatched"].itertuples():
        src = Path(f"small/{p.frame}.json")
        if not src.exists():
            continue
        print(p.frame, p.x, p.y)
        for x, s, c, q, a, b, u, v in json.loads(src.read_text()):
            d = math.hypot((a + u) / 6 - p.x, (b + v) / 6 - p.y)
            if d < 14:
                print(x, s, c, round(q, 2), round(d, 1))


def run_small_control():
    from pathlib import Path
    import sys, json

    sys.path.insert(0, str(Path.cwd().parents[1]))
    from video_intelligence import l1
    import cv2, numpy as np, pandas as pd

    names = l1.EDNET_CANONICAL_NAMES
    ids = {v: k for k, v in names.items()}
    rows = []
    for start in (10340, 10580):
        tracker = l1.make_tracker("fasttrack", 0.35, 0.15, 30, "0")
        for f in range(start, start + 150, 6):
            data = json.loads(Path(f"small/{f}.json").read_text())
            a = np.array(
                [
                    [x, y, u, v, q, ids[c]]
                    for _, size, c, q, x, y, u, v in data
                    if size == 1280 and q > 0.15
                ],
                dtype=np.float32,
            )
            a[:, [1, 3]] -= 880
            d = l1.DetectionSet(a[:, :4], a[:, 4], a[:, 5].astype(np.int32))
            im = cv2.copyMakeBorder(
                cv2.imread(f"small/{f}.jpg"), 320, 0, 0, 0, cv2.BORDER_CONSTANT
            )
            for t in l1.update_tracker(tracker, d, im, names):
                if names[t.class_id] == "motorcycle":
                    rows.append(
                        [f, t.track_id, (t.x1 + t.x2) / 2, (t.y1 + t.y2) / 2 + 880]
                    )
    df = pd.DataFrame(rows, columns=["frame", "id", "x", "y"])
    df.to_csv("small/control.csv", index=False)
    marks = pd.read_csv("margin-flow/positions.csv")
    for p in marks[marks.actual == "unmatched"].itertuples():
        b = df[df.frame == p.frame]
        print(p.frame, p.x, round(np.hypot(b.x / 3 - p.x, b.y / 3 - p.y).min(), 1))


def run_small_link():
    from pathlib import Path
    import json, subprocess
    import numpy as np
    import pandas as pd
    import cv2
    from itertools import product

    out = Path("small")
    marks = pd.read_csv("margin-flow/positions.csv")
    orig = pd.read_csv("../../artifacts/l3/approach30/kinematics.csv")
    orig = orig[orig.kinematics_valid & orig.class_name.eq("motorcycle")]
    raw = {}
    for file in out.glob("[0-9]*.json"):
        raw[int(file.stem)] = np.array(
            [
                [(a + u) / 2, (b + v) / 2, q]
                for x, s, c, q, a, b, u, v in json.loads(file.read_text())
                if s == 1280 and c == "motorcycle" and q > 0.15 and b >= 1200
            ]
        )
    # A candidate must move consistently through three real observations.
    # No filling gaps, no sharing detections, no labels in the matching step.
    edges = {}
    incoming = {}
    for f in sorted(raw):
        if f - 6 not in raw or f + 6 not in raw:
            continue
        opts = []
        for i, j, k in product(
            range(len(raw[f - 6])), range(len(raw[f])), range(len(raw[f + 6]))
        ):
            a, b, c = raw[f - 6][i], raw[f][j], raw[f + 6][k]
            v, w = (b - a)[:2], (c - b)[:2]
            err = np.linalg.norm(v - w)
            if (
                err > 12
                or max(np.linalg.norm(v), np.linalg.norm(w)) > 85
                or max(a[2], b[2], c[2]) < 0.35
            ):
                continue
            opts.append((err, (f - 6, i), (f, j), (f + 6, k)))
        for _, a, b, c in sorted(opts):
            if (
                edges.get(a, b) != b
                or incoming.get(b, a) != a
                or edges.get(b, c) != c
                or incoming.get(c, b) != b
            ):
                continue
            edges[a] = b
            incoming[b] = a
            edges[b] = c
            incoming[c] = b
    rows = []
    for tid, start in enumerate(sorted(edges.keys() - incoming.keys()), 1):
        p = start
        while p:
            f, i = p
            x, y, q = raw[f][i]
            rows.append((f, tid, x, y, q))
            p = edges.get(p)
    tracks = pd.DataFrame(rows, columns=["frame", "id", "x", "y", "confidence"])
    tracks.to_csv(out / "linked.csv", index=False)
    for p in marks[marks.actual == "unmatched"].itertuples():
        b = tracks[tracks.frame == p.frame]
        d = np.hypot(b.x / 3 - p.x, b.y / 3 - p.y)
        if d.empty or d.min() > 13:
            print("missing", p.frame, p.x)
            continue
        t = tracks[tracks.id == b.loc[d.idxmin(), "id"]]
        print(
            p.frame,
            p.x,
            "id",
            t.id.iloc[0],
            len(t),
            "samples",
            t.frame.min(),
            t.frame.max(),
            "error",
            round(d.min(), 1),
        )
    print("tracklets", tracks.id.nunique(), "observations", len(tracks))

    def draw(im, x, y, tid, color):
        p = round(x * 0.625), round((y - 1200) * 0.625)
        cv2.circle(im, p, 18, (20, 20, 20), 5, 16)
        cv2.circle(im, p, 18, color, 3, 16)
        for c, w in [((20, 20, 20), 5), (color, 2)]:
            cv2.putText(im, str(tid), (p[0] + 18, p[1] - 12), 0, 0.65, c, w, 16)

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
            "1600x680",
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
            str(out / "riders.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f in sorted(raw):
            a = np.full((680, 1600, 3), (25, 21, 18), np.uint8)
            im = cv2.resize(
                cv2.imread(str(out / f"{f}.jpg")),
                (800, 600),
                interpolation=cv2.INTER_AREA,
            )
            left, right = a[80:, :800], a[80:, 800:]
            left[:] = right[:] = im
            for p in orig[orig.source_frame == f].itertuples():
                if p.center_x < 1280 and p.center_y >= 1200:
                    draw(left, p.center_x, p.center_y, p.track_id, (51, 198, 251))
            for p in tracks[tracks.frame == f].itertuples():
                draw(right, p.x, p.y, p.id, (205, 242, 62))
            for x, label in [
                (25, "Original motorcycle tracks"),
                (825, "Motion-linked detections"),
                (1410, f"{f * 1001 / 30000:.1f} s"),
            ]:
                cv2.putText(a, label, (x, 50), 0, 0.86, (245, 245, 245), 2, 16)
            ff.stdin.write(a.tobytes())
    finally:
        ff.stdin.close()
        assert ff.wait() == 0


def run_small_replay():
    from pathlib import Path
    import sys, json
    import cv2

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / ".experiments/ednet-tensorrt-cpp/python-packages"))
    from video_intelligence import l1

    out = root / "small"
    out.mkdir(exist_ok=True)
    net = l1.RoadUserDetector(
        "ednet-trt",
        str(
            repo
            / ".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine"
        ),
        "0",
        1280,
        0.05,
        0.5,
        800,
        False,
    )
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    for start in (10340, 10580):
        cap.set(1, start)
        for f in range(start, start + 150, 6):
            if f != start:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            path = out / f"{f}.json"
            if path.exists():
                continue
            data = []
            cv2.imwrite(str(out / f"{f}.jpg"), im[-960:, :1280])
            for x, size in [(0, 1280), (0, 960), (0, 640), (480, 640)]:
                tile = cv2.resize(im[-size:, x : x + size], (1280, 1280))
                d = net._infer(tile)
                for box, score, c in zip(d.boxes, d.scores, d.classes):
                    xy = box * size / 1280 + [x, 2160 - size, x, 2160 - size]
                    data.append(
                        [x, size, net.names[int(c)], float(score), *xy.tolist()]
                    )
            path.write_text(json.dumps(data))
            if f in (10400, 10640):
                print(f, flush=True)
    cap.release()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "small_check": run_small_check,
        "small_control": run_small_control,
        "small_link": run_small_link,
        "small_replay": run_small_replay,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
