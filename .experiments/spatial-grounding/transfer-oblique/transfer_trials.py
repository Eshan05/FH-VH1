"""Transfer trials: run one study per process; see README for inputs."""


def run_check_transfer():
    from geometry_local import cv2, data, mapping, np, out, pd, stream, transform
    from network_queues import family

    for key in ("M", "I"):
        if key == "I":
            initial = (out / "I.jsonl").read_bytes()
            assert (out / "extended.jsonl").read_bytes().startswith(initial)
        D = data("M" if key == "M" else "extended")
        print(
            key,
            len(D),
            np.percentile([r[2] for r in D.values()], [50, 95, 100]),
            min(r[1] for r in D.values()),
        )
        lanes = stream(key).lanes
        counts = []
        for f, (h, n, e, p, d) in D.items():
            if f * 1.001 / 30 < (158 if key == "M" else 310):
                continue
            bands = {}
            for r, a in zip(
                p.itertuples(),
                transform(mapping(key, h), p[["x", "y"]].values) if len(p) else [],
            ):
                if family(r.class_name) != "large":
                    continue
                for band, poly in lanes:
                    if cv2.pointPolygonTest(poly, tuple(a), False) >= 0:
                        if key == "M" or band.key.startswith("NW-E/paint"):
                            bands[band.key] = bands.get(band.key, 0) + 1
                        break
            counts.append(max(bands.values(), default=0))
        print("3 bodies same band", sum(x >= 3 for x in counts), len(counts))
        q = pd.read_csv(out / (key + "-compare-groups.csv"), dtype={"ids": str})
        marks = pd.read_csv(out / (key + "-compare-marks.csv"))
        if key == "M":
            marks = marks[(marks.width == 10.5) & (marks.length == 40)]
        print(
            marks.groupby("model")[
                ["visible", "detected", "tracked", "matched", "members"]
            ].sum()
        )
        for model, g in q.groupby("model"):
            spans = []
            for f, part in g.groupby("frame"):
                ids = set(map(int, " ".join(part.ids).split()))
                p = D[f][3]
                xy = p[p.track_id.isin(ids)][["x", "y"]].values
                spans.append(
                    np.ptp(xy @ ([0.53, -0.848] if key == "M" else [-0.845, 0.535]))
                )
            print(
                model,
                "predicted spans",
                np.percentile(spans, [0, 50, 100]),
                "latency frames",
                sorted(set(g.available - g.frame)),
            )
        if key == "I":
            print(marks.round(1).to_string(index=False))


def run_compare():
    from geometry_local import (
        QueueStream,
        S,
        cv2,
        data,
        json,
        mapping,
        np,
        out,
        pd,
        refpoints,
        stream,
        sys,
        transform,
    )
    from audit import score, product
    from network_queues import CausalLine
    from itertools import groupby
    import hashlib

    assert (
        hashlib.sha256((out / "reference.json").read_bytes()).hexdigest()
        == "b16033e2c60ad3fda0832a6dfbe0a99f1d52caf5dc7032110c3fc64c2c37f1e4"
    )

    def replay(key, w, l, make, D, probe=False):
        s = stream(key, w, l, make)
        rows = {}
        calls = []
        if probe:
            assert s.prepare.__func__ is CausalLine.prepare
            m = sys.monitoring
            m.use_tool_id(3, "check causal")
            m.register_callback(
                3, m.events.PY_START, lambda code, offset: calls.append(code)
            )
            m.set_local_events(3, CausalLine.prepare.__code__, m.events.PY_START)
        try:
            for f, (h, n, e, p, d) in D.items():
                r = s.push(f, p, S @ mapping(key, h, w, l))
                if r:
                    rows[r[0]] = r[1]
            while s.pending:
                f, z = s.emit()
                rows[f] = z
        finally:
            if probe:
                m.set_local_events(3, CausalLine.prepare.__code__, 0)
                m.register_callback(3, m.events.PY_START, None)
                m.free_tool_id(3)
                assert calls and all(c is CausalLine.prepare.__code__ for c in calls)
        assert list(rows) == list(D)
        return rows, len(calls)

    def run(key):
        multi = key == "M"
        D = data("M" if multi else "extended")
        assert list(D) == list(range(2820, 9140, 6) if multi else range(8280, 11971, 6))
        onset, clear = (143, 158) if multi else (294, 310)
        refs = json.loads((out / "reference.json").read_text())[key]
        metrics = []
        marks = []
        groups = []
        for w, l in product([9, 10.5, 12], [30, 40, 50]) if multi else [(0, 0)]:
            lanes = stream(key, w, l).lanes
            for name, make in [
                ("Q0", lambda: QueueStream(0)),
                ("Q1", lambda: QueueStream(1)),
                ("CL", CausalLine),
            ]:
                rows, count = replay(key, w, l, make, D)
                if name == "CL":
                    checked, count = replay(key, w, l, make, D, True)
                    assert rows == checked
                selected = {
                    f: [g for g in z if multi or g[2].startswith("NW-E/paint")]
                    for f, z in rows.items()
                }
                hits = [f for f, z in selected.items() if z]
                runs = [
                    list(g)
                    for _, g in groupby(enumerate(hits), lambda a: a[1] - 6 * a[0])
                ]

                def coverage(a, b):
                    frames = [f for f in D if a <= f * 1.001 / 30 < b]
                    return [sum(bool(selected[f]) for f in frames), len(frames)]

                metrics.append(
                    [
                        w,
                        l,
                        name,
                        count,
                        *coverage(0, onset),
                        *coverage(onset, clear),
                        *coverage(clear, 500),
                        len(runs),
                        max(map(len, runs), default=0),
                        hits[0] if hits else None,
                        hits[-1] if hits else None,
                    ]
                )
                for f in hits:
                    groups.extend([[w, l, name, *g] for g in selected[f]])
                for t in map(int, refs):
                    f = t * 30
                    h, n, e, p, d = D[f]
                    a = refpoints(key, t)
                    if len(a):
                        xy = transform(mapping(key, h, w, l), a)
                        a = a[
                            [
                                (multi or point[0] >= 2560)
                                and any(
                                    (multi or b.key.startswith("NW-E/paint"))
                                    and cv2.pointPolygonTest(poly, tuple(v), False) >= 0
                                    for b, poly in lanes
                                )
                                for v, point in zip(xy, a)
                            ]
                        ]
                    ids = {int(i) for g in selected[f] for i in g[-1].split()}
                    q = p[p.track_id.isin(ids)][["x", "y"]].values

                    def span(v):
                        return (
                            np.ptp(v @ ([0.53, -0.848] if multi else [-0.845, 0.535]))
                            if len(v) > 1
                            else np.nan
                        )

                    marks.append(
                        [
                            w,
                            l,
                            name,
                            t,
                            len(a),
                            *[
                                score(a, v, 7 if multi else 40)
                                for v in (d, p[["x", "y"]].values, q)
                            ],
                            len(q),
                            span(a),
                            span(q),
                        ]
                    )
            print(key, w, l, metrics[-1], flush=True)
        for suffix, values, cols in [
            (
                "summary",
                metrics,
                "calls negative nnegative formation nformation sustained nsustained runs longest first last",
            ),
            (
                "marks",
                marks,
                "t visible detected tracked matched members reference_px predicted_px",
            ),
            ("groups", groups, "frame available band tail head ids"),
        ]:
            pd.DataFrame(values, columns=("width length model " + cols).split()).to_csv(
                out / (key + "-compare-" + suffix + ".csv"), index=False
            )

    run(sys.argv[1])


def run_pilot():
    from geometry_local import cv2, data, json, np, out, pd, refpoints, sys, transform
    from audit import score
    import subprocess

    zoom = {
        f: np.array(p).reshape(-1, 2)
        for f, size, p in map(json.loads, (out / "zoom.jsonl").read_text().splitlines())
    }
    assert len(zoom) == 252, len(zoom)
    video = "robust" if "--robust" in sys.argv else "pilot"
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
            "1280x540",
            "-r",
            "5",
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
            str(out / (video + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    results = []
    for k, ts in [("M", [110, 175, 235, 285]), ("I", [289, 344, 370, 393])]:
        d = np.load(out / (k + "-road.npz"))
        views, mats = d["views"], d["mats"]
        D = data("M" if k == "M" else "extended")
        offset = np.array([2540, 400] if k == "M" else [2240, 0])
        scale = 1 if k == "M" else 2.5
        for fn in ["reference", "extra"]:
            for t, pts in json.loads((out / (fn + ".json")).read_text())[k].items():
                f = int(t) * 30
                i = list(d["frames"]).index(f)
                a = np.array(pts).reshape(-1, 2)
                if fn == "reference":
                    a = (refpoints(k, int(t)) - offset) / scale
                elif k == "M":
                    a = a / 2 + [120, 150]
                else:
                    a = a * 1.6
                if len(a):
                    v = transform(mats[i], a)
                    a = a[
                        np.all((v >= 0) & (v < [64, 320]), axis=1)
                        & (a[:, 0] >= (0 if k == "M" else 128))
                    ]
                r = 7 if k == "M" else 16
                base = (D[f][-1] - offset) / scale
                results.append(
                    [
                        k,
                        fn,
                        t,
                        len(a),
                        score(a, base, r),
                        score(a, zoom[f], r) if k == "M" else None,
                    ]
                )
        tables = [
            pd.read_csv(out / (k + "-" + n + ".csv"))
            .query("threshold==0.18")
            .set_index("frame")
            for n in ["occupancy", "robust" if video == "robust" else "persistent"]
        ]
        for t in ts:
            for f in range(t * 30 - 60, t * 30 + 60, 6):
                i = list(d["frames"]).index(f)
                im = views[i]
                panels = []
                for j, tab in enumerate(tables):
                    b = im.copy()
                    z = tab.loc[f]
                    if z.queue:
                        poly = transform(
                            np.linalg.inv(mats[i]),
                            np.float32(
                                [
                                    [0, z.lo * 20],
                                    [64, z.lo * 20],
                                    [64, z.hi * 20],
                                    [0, z.hi * 20],
                                ]
                            ),
                        )
                        cv2.polylines(b, [np.int32(poly)], True, (30, 200, 255), 2, 16)
                    if k == "M" and video == "pilot":
                        p = D[f][-1] - offset if j == 0 else zoom[f]
                        for pt in p:
                            cv2.circle(b, tuple(np.int32(pt)), 2, (255, 255, 0), 1, 16)
                        b = cv2.resize(b[130:310, 100:340], (640, 480))
                    if k == "M" and video == "robust":
                        b = cv2.resize(b[130:310, 100:340], (640, 480))
                    b = cv2.copyMakeBorder(b, 60, 0, 0, 0, 0)
                    s = f * 1.001 / 30
                    title = (
                        (["Native", "Adaptive crop"][j] + " detections  |  ")
                        if k == "M" and video == "pilot"
                        else ""
                    )
                    title += [
                        "Section occupancy",
                        "Variability adjusted"
                        if video == "robust"
                        else "Pixel persistence",
                    ][j]
                    cv2.putText(b, title, (12, 23), 0, 0.59, (255, 255, 255), 1, 16)
                    cv2.putText(
                        b,
                        f"{k}  {int(s // 60):02}:{s % 60:04.1f}   "
                        + ("Queue flagged" if z.queue else "No queue"),
                        (12, 49),
                        0,
                        0.58,
                        (30, 200, 255),
                        1,
                        16,
                    )
                    panels.append(b)
                frame = np.hstack(panels)
                proc.stdin.write(frame.tobytes())
                if f == t * 30:
                    samples.append(cv2.resize(frame, (480, 202)))
    proc.stdin.close()
    assert proc.wait() == 0
    c = cv2.VideoCapture(str(out / (video + ".mp4")))
    assert c.get(7) == 160 and all(c.grab() for _ in range(160))
    cv2.imwrite(str(out / (video + ".jpg")), np.vstack(samples[::2]))
    df = pd.DataFrame(results, columns="road set t marks native zoom".split())
    df.to_csv(out / "pilot.csv", index=False)
    print(df.groupby(["road", "set"]).sum(numeric_only=True))


def run_restart():
    from occupancy import cv2, estimate, json, longest, np, out, pd, sys

    cv2.setNumThreads(2)
    sys.argv = ["restart", "--robust"]
    labels = json.loads((out / "tail_labels.json").read_text())

    def texture(roads):
        # Stable local contrast as evidence of stopped bodies without an empty-road image.
        a = np.array(
            [
                cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
                for im in roads
            ],
            np.float32,
        )
        raw = []
        for i, b in enumerate(a):
            contrast = abs(b - cv2.GaussianBlur(b, (21, 21), 5)) > 16
            still = abs(b - a[max(0, i - 2)]) < 14
            raw.append((contrast & still).reshape(16, 20, 64).mean((1, 2)))
        return np.array(
            [np.mean(raw[max(0, i - 9) : i + 1], axis=0) for i in range(len(a))]
        )

    rows = []
    for k, starts in [
        ("O", [0]),
        ("M", [94, 165, 215, 255]),
        ("I", [276, 312, 345, 375]),
    ]:
        d = np.load(out / (k + "-road.npz"))
        a = d["roads"]
        frames = d["frames"]
        for t in starts:
            idx = list(frames).index(t * 30)
            tests = [("bg", estimate, 60), ("local", texture, 11)]
            if idx:
                tests.append(("saved", estimate, 11))
            for name, fn, warm in tests:
                values = (
                    fn(np.concatenate([a[:60], a[idx:]]))[60:]
                    if name == "saved"
                    else fn(a[idx:])
                )
                for j, v in enumerate(values):
                    lo, hi = longest(v >= 0.18)
                    rows.append(
                        [k, t, name, frames[idx + j], j >= warm, hi - lo >= 3, lo, hi]
                    )
    df = pd.DataFrame(rows, columns="road start model frame ready active lo hi".split())
    df.to_csv(out / "restart.csv", index=False)
    for (k, t, m), g in df.groupby(["road", "start", "model"]):
        if k == "O":
            print(
                m,
                [
                    (i, len(z), int(z.active.sum()))
                    for i in [12, 48, 68]
                    if len(
                        z := g[
                            (g.frame >= i * 30)
                            & (g.frame < {12: 48, 48: 68, 68: 94}[i] * 30)
                        ]
                    )
                ],
            )
        else:
            z = g.iloc[60:]
            if t in [94, 276]:
                print(
                    k,
                    m,
                    "negative",
                    z[z.frame * 1.001 < (143 if k == "M" else 294) * 30].active.sum(),
                )
                z = z[z.frame * 1.001 >= (158 if k == "M" else 310) * 30]
            print(k, t, m, int(z.active.sum()), len(z))
        if k == "M" and t == 94:
            print(
                [
                    (
                        i,
                        int(g[g.frame == int(i) * 30].hi.iloc[0])
                        if g[g.frame == int(i) * 30].active.iloc[0]
                        else None,
                    )
                    for i in labels["M"]
                ]
            )


def run_verify():
    from geometry_local import cv2, data, np, out, quad, transform

    D = data("M")
    a = []
    for t in [0, 100, 130, 152, 165, 189, 215, 255, 300]:
        if t and t * 30 not in D:
            continue
        im = cv2.imread(str(out / f"m{t}.jpg"))
        h = D[t * 30][0] if t else np.array([[1.0, 0, -2400], [0, 1, -320], [0, 0, 1]])
        mat = np.linalg.inv(h)
        poly = transform(mat, quad) - [2400, 320]
        cv2.polylines(im, [np.int32(poly)], True, (0, 255, 255), 1, 16)
        b = cv2.resize(im[190:370, 220:450], (460, 360))
        cv2.putText(b, str(t), (5, 25), 0, 0.7, (0, 255, 255), 1)
        a.append(b)
    while len(a) % 3:
        a.append(np.zeros_like(a[0]))
    cv2.imwrite(
        str(out / "registered.jpg"),
        np.vstack([np.hstack(a[i : i + 3]) for i in range(0, len(a), 3)]),
    )


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "check_transfer": run_check_transfer,
        "compare": run_compare,
        "pilot": run_pilot,
        "restart": run_restart,
        "verify": run_verify,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
