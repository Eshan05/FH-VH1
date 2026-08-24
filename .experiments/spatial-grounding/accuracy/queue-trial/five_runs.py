"""Five runs: run one study per process; see README for inputs."""


def run_five():
    import sys, json, cv2
    from pathlib import Path
    from collections import Counter, defaultdict

    out = Path(__file__).resolve().parent
    sys.path.insert(0, str(Path.cwd()))
    sys.path.append(
        str(Path(".experiments/ednet-tensorrt-cpp/python-packages").resolve())
    )
    from video_intelligence import l1

    cv2.setNumThreads(2)
    cfg = json.loads(
        Path("artifacts/pybench/trtIntersection120/summary.json").read_text()
    )["config"]
    det = l1.RoadUserDetector(
        cfg["backend"], cfg["model"], "0", 1280, 0.15, 0.5, 800, False
    )
    for i, t in enumerate([128, 153, 286, 42, 240]):
        dest = out / f"five-{i}.json"
        if dest.exists():
            continue
        name = "Multi_Road" if i in (0, 4) else "Intersection"
        path = Path("artifacts/originals") / (name + "_Merged.MP4")
        cap = cv2.VideoCapture(str(path))
        roi = l1.load_roi_polygons(
            Path(cfg["roi_config"]), path.name, int(cap.get(3)), int(cap.get(4))
        )
        tracker = l1.make_tracker("fasttrack", 0.35, 0.15, 30, "0")
        votes = defaultdict(Counter)
        ids = {}
        rows = {}
        cap.set(1, round(t * cap.get(5)) - 30)
        for f in range(-30, 151, 6):
            ok, a = cap.read()
            assert ok
            for _ in range(5):
                cap.grab()
            d = det.detect(a, "tiled", 1280, 0.2, "ownership", roi)
            tracks = l1.update_tracker(tracker, d, a, l1.EDNET_CANONICAL_NAMES)
            tracks = l1.compact_track_ids(l1.smooth_track_classes(tracks, votes), ids)
            rows[f] = [
                [
                    int(v.track_id),
                    l1.EDNET_CANONICAL_NAMES[v.class_id],
                    v.x1,
                    v.y1,
                    v.x2,
                    v.y2,
                ]
                for v in tracks
            ]
        cap.release()
        dest.write_text(json.dumps(rows))
        print(i, sum(map(len, rows.values())), flush=True)


def run_five_forward():
    import cv2, json, numpy as np, subprocess
    from pathlib import Path
    from collections import defaultdict

    out = Path(__file__).resolve().parent
    import sys, csv

    sys.path.insert(0, str(out.parents[1] / "calibration"))
    from network_queues import Forecast

    errors = []
    cap = cv2.VideoCapture(str(out / "other-roads.mp4"))
    areas = [
        (1080, 940, 2800, 1908),
        (440, 180, 2360, 1260),
        (0, 1080, 1920, 2160),
        (960, 540, 2880, 1620),
        (0, 0, 3840, 2160),
    ]
    palette = [
        (90, 245, 160),
        (255, 210, 68),
        (65, 211, 255),
        (244, 135, 255),
        (80, 136, 255),
    ]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x780",
        "-r",
        "15",
        "-i",
        "-",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "five-history.mp4"),
    ]

    def stroke(img, p, q, color, dashed):
        length = np.linalg.norm(q - p)
        if length < 1:
            return
        for start in range(0, int(length), 10) if dashed else [0]:
            a = np.rint(p + (q - p) * start / length).astype(int)
            b = (
                np.rint(p + (q - p) * min(1, (start + 5) / length)).astype(int)
                if dashed
                else q
            )
            cv2.line(img, a, b, (12, 17, 20), 5, cv2.LINE_AA)
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)

    def draw_history(img, trails, now, visible):
        layers = defaultdict(list)
        for tid, h in trails.items():
            color = palette[tid % len(palette)]
            for (s, p), (t, q) in zip(h, h[1:]):
                if t - s <= 9:
                    layers[(now - t) // 9].append((p, q, color, t - s > 3))
        for age in sorted(layers, reverse=True):
            overlay = img.copy()
            for segment in layers[age]:
                stroke(overlay, *segment)
            alpha = max(0.22, 1 - 0.11 * age)
            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        for tid, _, age, p in visible:
            if age and trails[tid]:
                stroke(img, trails[tid][-1][1], p, palette[tid % len(palette)], True)

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, (x, y, r, b) in enumerate(areas):
            data = json.loads((out / f"five-{i}.json").read_text())
            rows = {
                int(f): {
                    t: np.array(v)
                    for t, k, *v in batch
                    if k not in ("person", "bicycle")
                }
                for f, batch in data.items()
            }
            trails = defaultdict(list)
            seen = set()
            model = Forecast()
            for f in range(-30, 0, 6):
                model.observe(f, rows[f])
            for n in range(75):
                ok, a = cap.read()
                assert ok
                a[0:60, 970:] = 0
                a[:60, 630:970] = 0
                t = [128, 153, 286, 42, 240][i] + n / 15
                cv2.putText(
                    a,
                    f"FastTrack   /   {int(t // 60):02}:{t % 60:04.1f}",
                    (944, 39),
                    0,
                    0.7,
                    (150, 240, 200),
                    2,
                    16,
                )
                cv2.putText(
                    a,
                    "Solid: sampled   /   Dashed: estimated",
                    (632, 37),
                    0,
                    0.45,
                    (203, 204, 208),
                    1,
                    16,
                )
                f = n // 3 * 6
                img = a[60:]
                occupied = []
                if not n % 3:
                    for tid, pred, age in model.predict(f):
                        if tid not in rows[f] or age != 6:
                            continue
                        truth = rows[f][tid]
                        u, v = truth.reshape(2, 2).mean(axis=0)
                        if not (x <= u < r and y <= v < b):
                            continue

                        def err(a):
                            return np.linalg.norm(
                                (a - truth).reshape(2, 2).mean(axis=0)
                            )

                        errors.append([i, f, tid, err(rows[f - 6][tid]), err(pred)])
                    model.observe(f, rows[f])
                visible = []
                for tid, box, age in model.predict(n * 2):
                    z = (box.reshape(2, 2) - [x, y]) * [1280 / (r - x), 720 / (b - y)]
                    u, v = np.int32(z.mean(axis=0))
                    if not (0 <= u < 1280 and 0 <= v < 720):
                        continue
                    seen.add(tid)
                    p = np.array([u, v], dtype=np.int32)
                    if not age:
                        trails[tid].append((n, p))
                    visible.append((tid, z, age, p))
                draw_history(img, trails, n, visible)
                for tid, z, age, (u, v) in visible:
                    color = palette[tid % len(palette)] if age < 6 else (150, 150, 150)
                    cv2.rectangle(img, *np.int32(z), color, 1, 16)
                    cv2.circle(img, (u, v), 3, color, -1, 16)
                    w = 9 * len(str(tid)) + 6
                    l = max(0, min(1279 - w, int(z[0, 0])))
                    for top in [int(z[0, 1]) - 18, int(z[1, 1]) + 1]:
                        if (
                            top < 0
                            or top > 701
                            or any(
                                l < j + w0 and j < l + w and abs(k - top) < 18
                                for j, k, w0 in occupied
                            )
                        ):
                            continue
                        occupied.append((l, top, w))
                        cv2.rectangle(
                            img, (l, top), (l + w, top + 17), (15, 20, 26), -1
                        )
                        cv2.putText(
                            img, str(tid), (l + 3, top + 13), 0, 0.45, color, 1, 16
                        )
                        break
                proc.stdin.write(a.tobytes())
            print(i, len(seen))
        proc.stdin.close()
        assert proc.wait() == 0
    cap.release()
    with (out / "forecast-history.csv").open("x", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["scene", "frame", "id", "hold", "forecast"])
        w.writerows(errors)
    print(len(errors), np.percentile(np.array(errors)[:, 3:], [50, 90], axis=0))


def run_five_video():
    import cv2, json, numpy as np, subprocess
    from pathlib import Path
    from collections import defaultdict

    out = Path(__file__).resolve().parent
    cap = cv2.VideoCapture(str(out / "other-roads.mp4"))
    areas = [
        (1080, 940, 2800, 1908),
        (440, 180, 2360, 1260),
        (0, 1080, 1920, 2160),
        (960, 540, 2880, 1620),
        (0, 0, 3840, 2160),
    ]
    palette = [
        (90, 245, 160),
        (255, 210, 68),
        (65, 211, 255),
        (244, 135, 255),
        (80, 136, 255),
    ]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x780",
        "-r",
        "15",
        "-i",
        "-",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "five-tracked.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, (x, y, r, b) in enumerate(areas):
            data = json.loads((out / f"five-{i}.json").read_text())
            rows = {
                int(f): {
                    t: np.array(v)
                    for t, k, *v in batch
                    if k not in ("person", "bicycle")
                }
                for f, batch in data.items()
            }
            trails = defaultdict(list)
            seen = set()
            for n in range(75):
                ok, a = cap.read()
                assert ok
                a[0:60, 970:] = 0
                a[:60, 630:970] = 0
                t = [128, 153, 286, 42, 240][i] + n / 15
                cv2.putText(
                    a,
                    f"FastTrack   /   {int(t // 60):02}:{t % 60:04.1f}",
                    (944, 39),
                    0,
                    0.7,
                    (150, 240, 200),
                    2,
                    16,
                )
                cv2.putText(
                    a,
                    "5 Hz   /   interpolated",
                    (652, 38),
                    0,
                    0.56,
                    (203, 204, 208),
                    1,
                    16,
                )
                f = n // 3 * 6
                img = a[60:]
                occupied = []
                for tid, box in rows[f].items():
                    if n % 3:
                        if tid not in rows[f + 6]:
                            continue
                        box = box + (rows[f + 6][tid] - box) * (n % 3) / 3
                    z = (box.reshape(2, 2) - [x, y]) * [1280 / (r - x), 720 / (b - y)]
                    u, v = np.int32(z.mean(axis=0))
                    if not (0 <= u < 1280 and 0 <= v < 720):
                        continue
                    seen.add(tid)
                    color = palette[tid % len(palette)]
                    h = trails[tid]
                    if h and h[-1][0] != n - 1:
                        h.clear()
                    h.append((n, (u, v)))
                    path = np.int32([p for _, p in h[-25:]])
                    cv2.polylines(img, [path], False, (10, 18, 22), 4, 16)
                    cv2.polylines(img, [path], False, color, 2, 16)
                    cv2.rectangle(img, *np.int32(z), color, 1, 16)
                    cv2.circle(img, (u, v), 3, color, -1, 16)
                    w = 9 * len(str(tid)) + 6
                    l = max(0, min(1279 - w, int(z[0, 0])))
                    for top in [int(z[0, 1]) - 18, int(z[1, 1]) + 1]:
                        if (
                            top < 0
                            or top > 701
                            or any(
                                l < j + w0 and j < l + w and abs(k - top) < 18
                                for j, k, w0 in occupied
                            )
                        ):
                            continue
                        occupied.append((l, top, w))
                        cv2.rectangle(
                            img, (l, top), (l + w, top + 17), (15, 20, 26), -1
                        )
                        cv2.putText(
                            img, str(tid), (l + 3, top + 13), 0, 0.45, color, 1, 16
                        )
                        break
                proc.stdin.write(a.tobytes())
            print(i, len(seen))
        proc.stdin.close()
        assert proc.wait() == 0
    cap.release()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "five": run_five,
        "five_forward": run_five_forward,
        "five_video": run_five_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
