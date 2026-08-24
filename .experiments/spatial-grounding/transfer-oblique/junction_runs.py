"""Junction runs: run one study per process; see README for inputs."""


def run_arrival():
    from arms import arms, json, matrix, np, out, pd, transform
    from network_queues import family
    from collections import defaultdict

    def run(tracks):
        rows = []
        for key, p in arms.items():
            matrix0 = matrix(p)
            h = defaultdict(list)
            prev = set()
            for f, obs in tracks:
                slow = []
                moving = []
                a = [r for r in obs if family(r[1]) == "large"]
                if a:
                    for r, (x, y) in zip(
                        a, transform(matrix0, np.array([r[2:] for r in a]))
                    ):
                        if not (0 <= x < 64 and 0 <= y < 320):
                            continue
                        i = r[0]
                        s = h[i]
                        if s and f - s[-1][0] > 12:
                            s.clear()
                        s.append((f, y))
                        recent = [v for v in s if f - v[0] <= 30]
                        dt = f - recent[0][0]
                        if dt < 18:
                            continue
                        speed = (y - recent[0][1]) * 30 / dt / 320
                        if speed > 0.075:
                            moving.append(i)
                        if y - min(z for _, z in s) < 16 or y - s[0][1] < 10:
                            continue
                        if -0.02 <= speed <= (0.075 if i in prev else 0.045):
                            slow.append((y, x, i))
                prev = set()
                for y, x, i in slow:
                    for z, w, j in slow:
                        if 6 < z - y <= 65 and abs(x - w) < 30:
                            prev.update([i, j])
                if f >= 60:
                    rows.append(
                        [
                            key,
                            f,
                            len(prev),
                            " ".join(map(str, sorted(prev))),
                            " ".join(map(str, moving)),
                        ]
                    )
        df = pd.DataFrame(rows, columns="arm frame count ids moving".split())
        df.to_csv(out / "arrival.csv", index=False)
        for k, g in df.groupby("arm"):
            hit = g["count"] >= 2
            print(
                k,
                int(hit.sum()),
                g[hit].frame.min() / 30,
                g[hit].frame.max() / 30,
                int((hit & ~hit.shift(fill_value=False)).sum()),
            )

    tracks = list(
        map(json.loads, (out / "junction_full.jsonl").read_text().splitlines())
    )
    assert len(tracks) == 1996
    run(tracks)


def run_flowmap():
    from arms import arms, cv2, json, np, out
    from collections import defaultdict

    a = cv2.imread(str(out / "overview.jpg")) // 2
    tr = defaultdict(list)
    for l in (out / "junction_full.jsonl").read_text().splitlines():
        if not l.endswith("]"):
            continue
        f, rows = json.loads(l)
        for i, kind, x, y in rows:
            tr[i].append((int(x), int(y)))
    for k, p in arms.items():
        cv2.polylines(a, [np.int32(p)], True, (255, 255, 255), 1)
    for v in tr.values():
        if np.linalg.norm(np.subtract(v[-1], v[0])) < 65:
            continue
        for i in range(0, len(v) - 2, 3):
            color = (0, 255, 255) if v[i + 2][0] > v[i][0] else (255, 180, 0)
            cv2.arrowedLine(a, v[i], v[i + 2], color, 1, 16, tipLength=0.25)
    cv2.imwrite(str(out / "flowmap.jpg"), a)


def run_junction_cache():
    from geometry_local import cv2, np, out, pd

    cv2.setNumThreads(2)
    c = cv2.VideoCapture("artifacts/originals/Intersection_Merged.MP4")
    c.set(1, 9890)
    ref = cv2.resize(c.read()[1], (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "overview.jpg"), ref)
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, 900, 0.01, 10)
    c.set(1, 0)
    stats = []
    dest = out / "junction"
    dest.mkdir(exist_ok=True)
    for f in range(0, 11971, 6):
        ok, a = c.read()
        assert ok
        for _ in range(5):
            c.grab()
        b = cv2.resize(a, (1280, 720), interpolation=cv2.INTER_AREA)
        p, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), pts, None
        )
        valid = status.ravel().astype(bool)
        train = valid & (np.arange(len(pts)) % 4 != 0)
        test = valid & ~train
        h, inliers = cv2.estimateAffinePartial2D(
            p[train], pts[train], ransacReprojThreshold=1.5
        )
        err = np.linalg.norm(cv2.transform(p[test], h) - pts[test], axis=2)
        stats.append([f, int(inliers.sum()), float(np.median(err))])
        assert cv2.imwrite(
            str(dest / f"{f}.jpg"), cv2.warpAffine(b, h, (1280, 720)), [1, 92]
        )
    pd.DataFrame(stats, columns=["frame", "inliers", "error"]).to_csv(
        out / "junction_registration.csv", index=False
    )
    print(np.max(stats, axis=0), np.min(stats, axis=0))


def run_junction_eval():
    from arms import arms, cv2, json, matrix, np, out, pd, sys, transform
    from cold import features, longest
    from network_queues import family
    from all_flow import directions

    cv2.setNumThreads(2)
    frames = list(range(0, 11971, 6))

    def strips():
        yy, xx = np.mgrid[:320, :64]
        points = np.column_stack([xx.ravel(), yy.ravel()])
        coords = np.float32(
            np.hstack(
                [
                    transform(np.linalg.inv(matrix(p)), points).reshape(320, 64, 2)
                    for p in arms.values()
                ]
            )
        )
        pack = np.memmap(
            out / "strips.raw",
            dtype="uint8",
            mode="w+",
            shape=(len(frames), 320, 512, 3),
        )
        for f in frames:
            a = cv2.imread(str(out / "junction" / f"{f}.jpg"))
            pack[f // 6] = cv2.remap(a, coords, None, cv2.INTER_LINEAR)
        sys.argv = ["cold", "--wide"]
        result = {}
        for j, k in enumerate(arms):
            x = features([a[:, 64 * j : 64 * j + 64] for a in pack])
            power = (x * x).mean(-1) + 144
            cc = (x[2:] * x[:-2]).mean(-1) / np.sqrt(power[2:] * power[:-2])
            tex = np.lib.stride_tricks.sliding_window_view(cc, 9, axis=0).mean(-1)
            result[k] = np.array([[longest(col >= 0.35) for col in t.T] for t in tex])
        np.savez(out / "arm_texture.npz", **result)

    def evaluate():
        tracks = list(
            map(json.loads, (out / "junction_full.jsonl").read_text().splitlines())
        )
        assert [f for f, _ in tracks] == frames
        directions(tracks)
        cache = np.load(out / "arm_texture.npz")
        rows = []
        for k, p in arms.items():
            spans = cache[k]
            mat = matrix(p)
            prev = set()
            hist = {}
            for j, (f, obs) in enumerate(tracks):
                bands = [[], []]
                a = [r for r in obs if family(r[1]) == "large"]
                if a:
                    for r, (x, y) in zip(
                        a, transform(mat, np.array([r[2:] for r in a]))
                    ):
                        if not (0 <= x < 64 and 0 <= y < 320):
                            continue
                        tid = r[0]
                        series = hist.setdefault(tid, [])
                        if series and f - series[-1][0] > 12:
                            series.clear()
                        series.append((f, y))
                        series[:] = [pt for pt in series if f - pt[0] <= 30]
                        dt = f - series[0][0]
                        if dt < 18:
                            continue
                        if abs(y - series[0][1]) * 30 / dt / 320 <= (
                            0.075 if tid in prev else 0.045
                        ):
                            bands[int(x >= 32)].append((y, tid))
                prev = set()
                for band in bands:
                    chain = []
                    for y, tid in sorted(band):
                        if chain and y - chain[-1][0] > 65:
                            chain = []
                        chain.append((y, tid))
                        if len(chain) >= 2:
                            prev.update(i for _, i in chain)
                if j < 10:
                    continue
                u, v = spans[j - 10]
                texture = u[1] - u[0] >= 3 or v[1] - v[0] >= 3
                rows.append(
                    [
                        k,
                        f,
                        texture,
                        len(prev),
                        texture or len(prev) >= 3,
                        *u,
                        *v,
                        " ".join(map(str, sorted(prev))),
                    ]
                )
        df = pd.DataFrame(
            rows, columns="arm frame texture count flag lo0 hi0 lo1 hi1 ids".split()
        )
        df.to_csv(out / "junction_flags.csv", index=False)
        for k, g in df.groupby("arm"):
            for lo, hi in (
                [(0, 294), (294, 310), (310, 400)]
                if k == "UR in"
                else [(0, 380), (380, 400)]
                if k == "LR in"
                else [(0, 400)]
            ):
                z = g[(g.frame * 1.001 >= lo * 30) & (g.frame * 1.001 < hi * 30)]
                print(
                    k,
                    lo,
                    len(z),
                    int(z.texture.sum()),
                    int((z["count"] >= 3).sum()),
                    int(z.flag.sum()),
                    int((z.flag & ~z.flag.shift(fill_value=False)).sum()),
                )

    if "strips" in sys.argv:
        strips()
    else:
        evaluate()


def run_junction_movie():
    from arms import cv2, json, np, out, pd
    from junction_continuity import Continuity

    continuity = Continuity()
    from collections import defaultdict, deque
    import subprocess

    df = pd.read_csv(out / "junction_flags.csv", keep_default_na=False)
    arr = pd.read_csv(out / "arrival.csv", keep_default_na=False, dtype={"ids": str})
    assert df[["arm", "frame"]].equals(arr[["arm", "frame"]])
    df["seen"] = arr.ids
    df["paired"] = arr["count"] >= 2
    df["simul"] = df.groupby("frame").paired.transform("sum")
    print("simultaneous pairs", df[df.simul >= 2].frame.nunique())
    byframe = dict(tuple(df.groupby("frame")))
    tr = defaultdict(lambda: deque(maxlen=9))

    def movie(name, rate):
        return subprocess.Popen(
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
                "1280x832",
                "-r",
                str(rate),
                "-i",
                "-",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / name),
            ],
            stdin=subprocess.PIPE,
        )

    full = movie("continuous-full.mp4", 25)
    short = movie("continuous-review.mp4", 5)
    close = movie("continuous-close.mp4", 5)
    times = [50, 150, 204, 237, 287, 310, 338, 365, 388, 396]
    n = 0
    stills = []
    for f, obs in map(
        json.loads, (out / "junction_full.jsonl").read_text().splitlines()
    ):
        groups = continuity.step(f, obs)
        for i, kind, x, y in obs:
            if tr[i] and tr[i][-1][0] != f - 6:
                tr[i].clear()
            tr[i].append((f, int(x), int(y)))
        if f < 60:
            continue
        b = cv2.imread(str(out / "junction" / f"{f}.jpg"))
        g = byframe[f]
        ids = {int(i) for s in g.seen for i in s.split()}
        for r in g.itertuples():
            if r.paired:
                ids.update(groups.get(r.arm, ()))
        for i, kind, x, y in obs:
            pts = np.int32([a[1:] for a in tr[i]])
            if len(pts) > 1 and np.linalg.norm(pts[-1] - pts[0]) > 5:
                cv2.polylines(b, [pts], False, (255, 210, 50), 2, 16)
                cv2.circle(b, tuple(pts[-1]), 3, (255, 210, 50), -1, 16)
            if i in ids:
                cv2.circle(b, tuple(pts[-1]), 10, (0, 245, 255), 3, 16)
        for name, (x, y) in zip(
            ["UR", "LL", "UL", "LR"], [(1080, 90), (300, 535), (370, 185), (907, 572)]
        ):
            cv2.rectangle(b, (x - 6, y - 22), (x + 36, y + 5), (20, 20, 20), -1)
            cv2.putText(b, name, (x, y), 0, 0.7, (255, 255, 255), 2, 16)
        b = cv2.copyMakeBorder(b, 0, 112, 0, 0, 0, value=(18, 18, 18))

        def label(txt, x, y, c=(235, 235, 235), size=0.55):
            cv2.putText(b, txt, (x, y), 0, size, c, 1, 16)

        sec = f * 1.001 / 30
        label(f"{int(sec // 60):02}:{sec % 60:04.1f}   INTERSECTION", 12, 748)
        label("Track trails", 260, 748, (255, 210, 50))
        label("Slowed pairs after approach", 420, 748, (0, 245, 255))
        label("Raw = unverified texture / grouping flag", 807, 748, (170, 175, 180))
        for j, r in enumerate(g.itertuples()):
            x = j * 160 + 12
            label(r.arm, x, 782)
            label(
                ("Raw" if r.flag else "-") + "   " + ("Pair" if r.paired else "-"),
                x,
                810,
                (0, 245, 255) if r.paired else (170, 175, 180),
            )
        full.stdin.write(b.tobytes())
        if f >= 11400:
            crop = cv2.resize(b[208:520, 510:990], (1280, 832))
            close.stdin.write(crop.tobytes())
            if f == 11964:
                cv2.imwrite(str(out / "continuous-frame.jpg"), crop)
        if any(abs(f - t * 30) < 90 for t in times):
            short.stdin.write(b.tobytes())
            n += 1
        if f in [t * 30 for t in times]:
            cv2.imwrite(str(out / f"continuous-{f // 30}.jpg"), b)
            stills.append(cv2.resize(b, (384, 250)))
    for p, name, count in [
        (full, "continuous-full.mp4", 1986),
        (short, "continuous-review.mp4", n),
        (close, "continuous-close.mp4", 96),
    ]:
        p.stdin.close()
        assert p.wait() == 0
        c = cv2.VideoCapture(str(out / name))
        assert c.get(7) == count and all(c.grab() for _ in range(count))
    print("frames", n)
    cv2.imwrite(
        str(out / "continuous-samples.jpg"),
        np.vstack([np.hstack(stills[i : i + 2]) for i in [2, 6, 8]]),
    )


def run_junction_tracks():
    from collect import Counter, cfg, cv2, defaultdict, json, l1, out
    import time

    det = l1.RoadUserDetector(
        cfg["backend"], cfg["model"], "0", 1280, 0.15, 0.5, 800, False
    )
    tracker = l1.make_tracker("fasttrack", 0.35, 0.15, 30, "0")
    votes = defaultdict(Counter)
    ids = {}
    with (out / "junction_full.jsonl").open("x") as fp:
        for f in range(0, 11971, 6):
            path = out / "junction" / f"{f}.jpg"
            for _ in range(300):
                if (out / "junction" / f"{min(f + 6, 11970)}.jpg").exists():
                    break
                time.sleep(1)
            img = cv2.imread(str(path))
            assert img.shape == (720, 1280, 3)
            img = cv2.copyMakeBorder(
                img, 280, 280, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
            d = det.detect(img, "full", 1280, 0.2, "ownership", [])
            tracks = l1.update_tracker(tracker, d, img, l1.EDNET_CANONICAL_NAMES)
            tracks = l1.compact_track_ids(l1.smooth_track_classes(tracks, votes), ids)
            rows = [
                [
                    int(v.track_id),
                    l1.EDNET_CANONICAL_NAMES[v.class_id],
                    (v.x1 + v.x2) / 2,
                    (v.y1 + v.y2) / 2 - 280,
                ]
                for v in tracks
            ]
            print(json.dumps([f, rows]), file=fp, flush=True)
            if f % 1800 == 0:
                print(f, len(rows), flush=True)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "arrival": run_arrival,
        "flowmap": run_flowmap,
        "junction_cache": run_junction_cache,
        "junction_eval": run_junction_eval,
        "junction_movie": run_junction_movie,
        "junction_tracks": run_junction_tracks,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
