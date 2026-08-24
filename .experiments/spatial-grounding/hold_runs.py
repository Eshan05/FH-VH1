"""Hold runs: run one study per process; see README for inputs."""


def run_hold_eval():
    import sys, json
    from pathlib import Path
    import numpy as np, pandas as pd
    from motion_rule import link

    sys.path.insert(0, str(Path.cwd().parents[1]))
    from video_intelligence import l1
    from scipy.optimize import linear_sum_assignment

    frame = np.zeros((2160, 3840, 3), np.uint8)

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

    marks = json.loads(Path("hold/marks.json").read_text())
    for name, refs in marks.items():
        out = Path("hold") / name
        net = Replay()
        tracker = l1.make_tracker("fasttrack", 0.35, 0.15, 30, "0")
        polygons = l1.load_roi_polygons(
            "../../configs/l1_rois.json", name + "_Merged.MP4", 3840, 2160
        )
        raw = {}
        baseline = []
        ox, oy, r = (700, 385, 13) if name == "Intersection" else (800, 715, 7)
        for i, p in enumerate(
            sorted((Path("../tracking/merge") / (name + "120")).glob("*.json"))[:25]
        ):
            net.it = iter(json.loads(p.read_text())["raw"])
            d = net.detect(frame, "tiled", 1280, 0.2, "ownership", polygons)
            raw[i * 6] = np.array(
                [
                    [(a + u) / 2, (b + v) / 2, q]
                    for (a, b, u, v), q, c in zip(d.boxes, d.scores, d.classes)
                    if c == 3 and q > 0.15
                ]
            )
            for t in l1.update_tracker(tracker, d, frame, l1.EDNET_CANONICAL_NAMES):
                if t.class_id == 3:
                    baseline.append(
                        [i * 6, t.track_id, (t.x1 + t.x2) / 2, (t.y1 + t.y2) / 2]
                    )
        orig = pd.DataFrame(baseline, columns=["frame", "id", "x", "y"])
        linked = link(raw)
        audit = []
        for kind, data in [("original", orig), ("motion", linked)]:
            data.x = data.x / 2 - ox
            data.y = data.y / 2 - oy
            data.to_csv(out / (kind + ".csv"), index=False)
            for j in range(5):
                labels = [k for k, v in refs.items() if v[j]]
                pts = np.array([refs[k][j] for k in labels])
                group = data[data.frame == 36 * j]
                dist = np.linalg.norm(
                    pts[:, None] - group[["x", "y"]].to_numpy()[None], axis=2
                )
                match = dict(
                    zip(*linear_sum_assignment(np.where(dist <= r, dist, 1e5)))
                )
                for a, key in enumerate(labels):
                    hit = a in match and dist[a, match[a]] <= r
                    audit.append(
                        [key, j * 6, kind, int(group.iloc[match[a]].id) if hit else 0]
                    )
        result = pd.DataFrame(audit, columns=["rider", "index", "method", "id"])
        result.to_csv(out / "audit.csv", index=False)
        print(
            name,
            result.pivot(index=["rider", "method"], columns="index", values="id")
            .fillna(-1)
            .astype(int)
            .to_string(),
        )


def run_hold_frames():
    from pathlib import Path
    import cv2, json

    for name in ["Multi_Road", "Intersection"]:
        out = Path("hold") / name
        out.mkdir(exist_ok=True, parents=True)
        cap = cv2.VideoCapture(f"../../artifacts/originals/{name}_Merged.MP4")
        for i, file in enumerate(
            sorted((Path("../tracking/merge") / (name + "120")).glob("*.json"))[:25]
        ):
            f = json.loads(file.read_text())["source"]
            if i == 0:
                cap.set(1, f)
            else:
                for _ in range(5):
                    assert cap.grab()
            assert round(cap.get(1)) == f
            ok, im = cap.read()
            assert ok
            cv2.imwrite(
                str(out / f"{i}.jpg"),
                cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA),
                [1, 95],
            )
            if i == 12:
                cv2.imwrite(
                    str(out / "mid.jpg"),
                    cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA),
                )
        cap.release()


def run_hold_video():
    import cv2, subprocess, json
    from pathlib import Path
    import numpy as np, pandas as pd

    marks = json.loads(Path("hold/marks.json").read_text())
    ink = (22, 19, 16)

    def text(im, x, y, msg, size=0.68):
        cv2.putText(im, msg, (x, y), 0, size, (245, 245, 245), 2, 16)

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
            "1600x600",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "hold/validation.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for name, refs in marks.items():
            out = Path("hold") / name
            ox, oy = (700, 385) if name == "Intersection" else (800, 715)
            tables = [pd.read_csv(out / (n + ".csv")) for n in ["original", "motion"]]
            checks = pd.read_csv(out / "audit.csv")
            for i in range(25):
                im = cv2.imread(str(out / f"{i}.jpg"))
                pad = 0 if name == "Intersection" else 160
                crop = cv2.resize(
                    im[oy : oy + 330, ox - pad : ox - pad + 570],
                    (800, 464),
                    interpolation=cv2.INTER_CUBIC,
                )
                a = np.full((600, 1600, 3), ink, np.uint8)
                for j, d in enumerate(tables):
                    c = (55, 197, 255) if not j else (197, 239, 62)
                    v = a[66:530, j * 800 : j * 800 + 800]
                    v[:] = crop
                    text(a, 24 + j * 800, 42, ["FastTrack", "Motion linking"][j], 0.84)
                    text(
                        a,
                        542 + j * 800,
                        42,
                        ["Intersection", "Distant road"][int(bool(pad))],
                    )
                    for p in d[d.frame == 6 * i].itertuples():
                        x, y = round((p.x + pad) * 800 / 570), round(p.y * 464 / 330)
                        if not (0 <= x < 800 and 0 <= y < 464):
                            continue
                        for color, w in [(ink, 5), (c, 2)]:
                            cv2.circle(v, (x, y), 13, color, w, 16)
                            cv2.putText(
                                v,
                                str(p.id),
                                (min(x + 13, 745), max(y - 10, 20)),
                                0,
                                0.62,
                                color,
                                w,
                                16,
                            )
                    for key, positions in refs.items():
                        if i % 6 or not positions[i // 6]:
                            continue
                        x, y = positions[i // 6]
                        cv2.circle(
                            v,
                            (round((x + pad) * 800 / 570), round(y * 464 / 330)),
                            3,
                            (255, 255, 255),
                            -1,
                            16,
                        )
                a[66:530, 798:802] = ink
                text(a, 24, 573, "White dot = manual check")
                text(
                    a,
                    820,
                    573,
                    "IDs are local to each tracker"
                    if not pad
                    else "Watch the ID changes: 5 to 18 and 12 to 16",
                )
                ff.stdin.write(a.tobytes())
    finally:
        ff.stdin.close()
        assert ff.wait() == 0


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "hold_eval": run_hold_eval,
        "hold_frames": run_hold_frames,
        "hold_video": run_hold_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
