"""Survey runs: run one study per process; see README for inputs."""


def run_picks():
    import cv2, numpy as np
    from pathlib import Path

    out = Path(__file__).parent
    for key, name, times in [
        ("M", "Multi_Road", [0, 100, 130, 152, 165, 189, 215, 255, 300]),
        ("I", "Intersection", [282, 296, 304, 312, 321, 329]),
    ]:
        c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        a = []
        for t in times:
            c.set(1, t * 30)
            im = c.read()[1]
            if key == "M":
                b = im[500:690, 2640:2840].copy()
                cv2.imwrite(str(out / f"m{t}.jpg"), im[320:960, 2400:3040])
                for x in range(0, 200, 20):
                    for y in range(0, 190, 20):
                        cv2.circle(b, (x, y), 1, (0, 255, 255), -1)
                b = cv2.resize(b, None, fx=2, fy=2)
            else:
                b = cv2.resize(im[:1080, 2240:], (480, 324))
                for x in range(0, 480, 50):
                    for y in range(0, 324, 50):
                        cv2.circle(b, (x, y), 1, (0, 255, 255), -1)
            cv2.putText(b, str(t), (0, 24), 0, 0.7, (0, 255, 255), 2)
            a.append(b)
        cv2.imwrite(
            str(out / (key + ".jpg")),
            np.vstack([np.hstack(a[i : i + 3]) for i in range(0, len(a), 3)]),
        )


def run_queue_stills():
    from pathlib import Path
    import cv2, zipfile

    root = Path(__file__).parent
    dest = root / "queue-stills"
    dest.mkdir(exist_ok=True)
    c = cv2.VideoCapture(str(root / "members_I.mp4"))
    assert c.get(7) == 280
    with zipfile.ZipFile(dest / "comparisons.zip", "w") as z:
        for i, t in enumerate([285, 304, 315, 326, 339, 352, 372, 390]):
            c.set(1, 35 * i + 17)
            ok, a = c.read()
            assert ok
            f = dest / f"{t}.png"
            assert cv2.imwrite(str(f), a)
            z.write(f, f.name)
            print(t, f.stat().st_size)


def run_raw_panel():
    from geometry_local import cv2, np, out

    for k, ts in [("M", [110, 175, 235, 285]), ("I", [289, 344, 370, 393])]:
        d = np.load(out / (k + "-road.npz"))
        panels = []
        for t in ts:
            i = list(d["frames"]).index(t * 30)
            a = d["views"][i]
            if k == "M":
                a = cv2.resize(a[150:290, 120:300], (360, 280))
            else:
                a = cv2.resize(a, (400, 300))
            for y in range(0, len(a), 40):
                for x in range(0, a.shape[1], 40):
                    cv2.circle(a, (x, y), 1, (0, 255, 255), -1)
            panels.append(a)
        cv2.imwrite(
            str(out / (k + "-raw.jpg")),
            np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]),
        )


def run_road_cache():
    from geometry_local import cv2, data, mapping, np, out, quad, stream, transform

    cv2.setNumThreads(2)
    for k, name in [("M", "Multi_Road"), ("I", "Intersection")]:
        D = data("M" if k == "M" else "extended")
        c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        c.set(1, min(D))
        if k == "M":
            corners = quad[[3, 2, 1, 0]]
        else:
            axes = [
                b.axis for b, p in stream(k).lanes if b.key.startswith("NW-E/paint")
            ]
            v = (axes[1] - axes[0]) / 2
            corners = np.vstack([(axes[0] - v)[[0, -1]], (axes[1] + v)[[-1, 0]]])[
                [0, 3, 2, 1]
            ]
        dst = np.float32([[0, 0], [64, 0], [64, 320], [0, 320]])
        roads = []
        views = []
        mats = []
        for f, (h, *_) in D.items():
            ok, a = c.read()
            assert ok
            for _ in range(5):
                c.grab()
            H = h if k == "M" else mapping(k, h)
            poly = transform(np.linalg.inv(H), corners)
            if f == min(D):
                print(k, poly, flush=True)
            mat = cv2.getPerspectiveTransform(np.float32(poly), dst)
            roads.append(cv2.warpPerspective(a, mat, (64, 320)))
            x, y, w, r = (2540, 400, 448, 448) if k == "M" else (2240, 0, 1600, 1200)
            size = (448, 448) if k == "M" else (640, 480)
            views.append(
                cv2.resize(a[y : y + r, x : x + w], size, interpolation=cv2.INTER_AREA)
            )
            mats.append(
                mat @ np.array([[w / size[0], 0, x], [0, r / size[1], y], [0, 0, 1]])
            )
        np.savez(
            out / (k + "-road.npz"), frames=list(D), roads=roads, views=views, mats=mats
        )
        c.release()


def run_tail_raw():
    from geometry_local import cv2, np, out

    times = {
        "M": [160, 170, 185, 200, 220, 245, 270, 295],
        "I": [311, 318, 330, 342, 356, 368, 382, 395],
        "O": list(range(0, 90, 6)),
    }
    for k, ts in times.items():
        d = np.load(out / (k + "-road.npz"))
        a = d["roads"]
        if k == "I":
            a = a[:, ::-1]
        strips = []
        for t in ts:
            b = np.vstack(
                [
                    np.zeros((22, 64, 3), np.uint8),
                    a[5 * t].copy()
                    if k == "O"
                    else a[list(d["frames"]).index(t * 30)].copy(),
                ]
            )
            cv2.putText(b, str(t), (2, 16), 0, 0.5, (255, 255, 255))
            b[22::20, :5] = [0, 255, 255]
            strips.append(b)
        cv2.imwrite(str(out / (k + "-tail.jpg")), np.hstack(strips))


def run_zoom():
    from geometry_local import Path, cv2, json, np, out, sys, transform

    sys.path.insert(0, str(Path.cwd()))
    sys.path.append(
        str(Path(".experiments/ednet-tensorrt-cpp/python-packages").resolve())
    )
    from video_intelligence import l1

    cfg = json.loads(
        Path("artifacts/pybench/trtIntersection120/summary.json").read_text()
    )["config"]
    det = l1.RoadUserDetector(
        cfg["backend"], cfg["model"], "0", 1280, 0.15, 0.5, 800, False
    )
    d = np.load(out / "M-road.npz")
    views, mats = d["views"], d["mats"]
    times = [
        int(t)
        for fn in ("reference", "extra")
        for t in json.loads((out / (fn + ".json")).read_text())["M"]
    ]
    with (out / "zoom.jsonl").open("x") as fp:
        for f, a, mat in zip(d["frames"], views, mats):
            if not any(abs(f - t * 30) <= 60 for t in times):
                continue
            poly = transform(
                np.linalg.inv(mat), np.float32([[0, 0], [64, 0], [64, 320], [0, 320]])
            )
            lane = np.linalg.norm(poly[0] - poly[1]) / 3
            size = int(np.clip(1280 * lane / 48, 256, min(a.shape[:2])))
            x, y = np.clip(
                np.rint(poly.mean(0) - size / 2).astype(int),
                0,
                np.array(a.shape[1::-1]) - size,
            )
            im = cv2.resize(
                a[y : y + size, x : x + size],
                (1280, 1280),
                interpolation=cv2.INTER_CUBIC,
            )
            b = det.detect(im, "full", 1280, 0.2, "ownership", [])
            pts = (b.boxes[:, :2] + b.boxes[:, 2:]) * size / 2560 + [x, y]
            print(json.dumps([int(f), size, pts.tolist()]), file=fp, flush=True)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "picks": run_picks,
        "queue_stills": run_queue_stills,
        "raw_panel": run_raw_panel,
        "road_cache": run_road_cache,
        "tail_raw": run_tail_raw,
        "zoom": run_zoom,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
