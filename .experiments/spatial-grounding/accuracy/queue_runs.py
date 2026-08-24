"""Queue runs: run one study per process; see README for inputs."""


def run_interior_eval():
    """Development-only: manually selected visible slow lines, not independent standstill labels."""
    from queue_trial import dest, points, np, pd, root
    from network_evidence import DEST, primary
    from continuity_base import clips
    from approach_views import transform
    from scipy.optimize import linear_sum_assignment
    import json

    c = next(clips("main"))
    folder = DEST / str(primary) / "map"
    raw = pd.read_csv(c.folder / "tracks.csv")
    offline = pd.read_csv(folder / "samples.csv.gz", low_memory=False)
    marks = json.loads((root / "interior_marks.json").read_text())
    # Correct a repeated manual pick shared with the outer line. Keep raw marks intact.
    marks["11804"]["median"].remove([343, 121])
    rows = []
    for name in ["bounded-0", "bounded-1", "bounded-2", "queues"]:
        q = pd.read_csv(folder / (name + ".csv"))
        for frame, lanes in marks.items():
            f = int(frame)
            assert f - 60 >= min(c.frames) and f + 60 <= max(c.frames)
            for side, centres in lanes.items():
                ref = np.array(centres) / 0.3 + [2240, 0]
                g = q[q.source_frame.eq(f) & q.band.eq("NW-E/paint1/" + side)]
                front = rear = length = np.nan
                hit = pred = 0
                if len(g):
                    z = g.nlargest(1, "span_m").iloc[0]
                    xy = points(z)[[0, -1]][::-1]
                    front, rear = np.linalg.norm(xy - ref[[0, -1]], axis=1)
                    length = abs(
                        np.linalg.norm(xy[0] - xy[1]) - np.linalg.norm(ref[0] - ref[-1])
                    )
                    ids = list(map(int, z.ids.split()))
                    t = offline if name == "queues" else raw
                    p = t[t.source_frame.eq(f) & t.track_id.isin(ids)][
                        ["x", "y"]
                    ].values
                    if name == "queues":
                        p = transform(np.linalg.inv(c.matrix(f)), p)
                    dist = np.linalg.norm(p[:, None] - ref[None, :], axis=2)
                    # Half a typical car width at this crop scale; no ID equivalence across feeds.
                    ii, jj = linear_sum_assignment(np.where(dist <= 40, dist, 1e5))
                    hit = int((dist[ii, jj] <= 40).sum())
                    pred = len(p)
                rows.append(
                    [name, f, side, len(g), len(ref), pred, hit, front, rear, length]
                )
    df = pd.DataFrame(
        rows,
        columns="mode frame side groups manual predicted matched front rear length".split(),
    )
    df.to_csv(dest / "interior-reviewed.csv", index=False)
    print(
        df[df.groupby(["frame", "side"]).length.transform("count").eq(4)]
        .groupby("mode")
        .length.mean()
    )
    for name, g in df.groupby("mode"):
        print(
            name,
            "covered",
            g.length.count(),
            "split",
            g.groups.gt(1).sum(),
            g[["manual", "predicted", "matched"]].sum().tolist(),
            g[["front", "rear", "length"]].mean().round().tolist(),
        )
    print(df.pivot(index=["frame", "side"], columns="mode", values="groups"))


def run_intersection_review():
    from queue_trial import dest, points, queues, np, pd, cv2, repo, subprocess
    from network_evidence import DEST, primary

    folder = DEST / str(primary) / "map"
    tables = [pd.read_csv(folder / f"bounded-{n}.csv") for n in range(3)] + [
        pd.read_csv(folder / "queues.csv")
    ]
    labels = ["Causal", "1 s", "2 s", "Offline"]
    rows = []
    for name, q in zip(labels, tables):
        for (f, side), line in queues.items():
            # Original marks stored with the upstream endpoint first.
            truth = (np.array(line) + [1200, 0]) * 2
            g = q[q.source_frame.eq(f) & q.band.str.endswith("/" + side)]
            xy = max(
                (points(r)[[0, -1]] for r in g.itertuples()),
                key=lambda p: np.linalg.norm(p[0] - p[1]),
            )
            if np.linalg.norm(truth[0] - xy[0]) > np.linalg.norm(truth[0] - xy[1]):
                xy = xy[::-1]
            rows.append(
                [
                    name,
                    f,
                    side,
                    len(g),
                    *np.linalg.norm(xy - truth, axis=1),
                    abs(
                        np.linalg.norm(xy[0] - xy[1])
                        - np.linalg.norm(truth[0] - truth[1])
                    ),
                ]
            )
    df = pd.DataFrame(
        rows, columns="mode frame side groups left_px right_px error_px".split()
    )
    df.to_csv(dest / "eof-only.csv", index=False)
    print(df.groupby("mode").mean(numeric_only=True), flush=True)
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cmd = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1536x936",
        "-r",
        "10",
        "-i",
        "-",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "intersection.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for start, end, zoom in [
            (10004, 10100, False),
            (10460, 10646, False),
            (10706, 10970, False),
            (11186, 11402, False),
            (11840, 11966, False),
            (11840, 11966, True),
        ]:
            cap.set(1, start)
            for f in range(start, end + 1, 6):
                ok, a = cap.read()
                assert ok
                for _ in range(5):
                    cap.grab()
                out = np.full((936, 1536, 3), 22, np.uint8)
                crop = a[:1080, 1920:] if zoom else a
                small = cv2.resize(crop, (768, 432), interpolation=cv2.INTER_AREA)

                def project(p):
                    return np.int32(
                        (p - ([1920, 0] if zoom else [0, 0])) * (0.4 if zoom else 0.2)
                    )

                for i, q in enumerate(tables):
                    b = small.copy()
                    for (t, side), line in queues.items():
                        if t == f:
                            cv2.line(
                                b,
                                *project((np.array(line) + [1200, 0]) * 2),
                                (255, 255, 255),
                                3,
                                16,
                            )
                    for g in q[q.source_frame.eq(f)].itertuples():
                        xy = project(points(g))
                        cv2.polylines(b, [xy], False, (130, 245, 75), 3, 16)
                        for p in xy[[0, -1]]:
                            cv2.circle(b, p, 4, (130, 245, 75), -1)
                    x = i % 2 * 768
                    y = i // 2 * 468
                    out[y + 36 : y + 468, x : x + 768] = b
                    cv2.putText(
                        out,
                        labels[i]
                        + f"   /   {f}   /   centre spans"
                        + ("   /   EOF" if f + 54 > 11966 else ""),
                        (x + 14, y + 25),
                        0,
                        0.64,
                        (245, 245, 245),
                        1,
                        16,
                    )
                for _ in range(16 if (f, "outer") in queues else 1):
                    proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


def run_lag_eval():
    from queue_trial import (
        dest,
        points,
        queues,
        negatives,
        np,
        pd,
        cv2,
        repo,
        subprocess,
    )
    from network_queues import inputs, replay, table, FPS, stride
    from continuity_base import clips, Clip
    from junction_evidence import alignment
    from collect import root, clips as windows
    from network_reports import measure, read, DEST, primary
    from types import SimpleNamespace
    from time import perf_counter

    feed = inputs(next(clips("main")))
    extra = root / "run"
    mats = alignment(extra)
    controls = [inputs(Clip(i, extra, seq, mats)) for i, seq in windows.items()]
    tables = []
    stats = []
    for lag in range(3):
        start = perf_counter()
        result, t = replay(feed, lag)
        elapsed = perf_counter() - start
        n = int(lag * FPS // stride)
        for stop in (95, 240, 330):
            prefix = feed[:stop]
            blank = [(f, d.iloc[:0], m) for f, d, m in feed[stop:]]
            expected = {f: result[f] for f, _, _ in prefix[: stop - n]}
            for test in [prefix, prefix + blank]:
                z, _ = replay(test, lag)
                assert all(z[f] == rows for f, rows in expected.items())
        control = {}
        for sample in controls:
            control.update(replay(sample, lag)[0])
        errors = sum(bool(control[f]) for f in negatives)
        q = table(result)
        assert (q.available_frame - q.source_frame).between(0, n * stride).all()
        tables.append(q)
        q.to_csv(dest / f"lag-{lag}.csv", index=False)
        stats.append(
            [
                lag,
                n * stride / FPS,
                len(q),
                errors,
                np.median(t),
                np.percentile(t, 95),
                len(feed) / elapsed,
            ]
        )

    folder = DEST / str(primary)
    k, _ = read(folder)
    checks = pd.read_csv(folder / "guarded-checks.csv")
    start = perf_counter()
    q, *_ = measure(k, primary, folder, offline_checks=checks)
    elapsed = perf_counter() - start
    tables.append(q)
    stats.append(
        ["offline", np.nan, len(q), np.nan, np.nan, np.nan, len(feed) / elapsed]
    )
    labels = ["Causal", "1 s budget", "2 s budget", "Offline"]
    rows = []
    for label, q in zip(labels, tables):
        for (f, side), line in queues.items():
            ref = 2 * np.linalg.norm(np.subtract(*line))
            g = q[q.source_frame.eq(f) & q.band.str.endswith("/" + side)]
            spans = [
                np.linalg.norm(np.subtract(*points(r)[[0, -1]])) for r in g.itertuples()
            ]
            rows.append([label, f, side, ref, max(spans, default=np.nan)])
    df = pd.DataFrame(rows, columns="mode frame side ref_px span_px".split())
    df["error"] = (df.ref_px - df.span_px).abs()
    df.to_csv(dest / "lag-errors.csv", index=False)
    print(df.groupby("mode").error.agg(["count", "mean"]))
    report = pd.DataFrame(
        stats,
        columns="mode max_seconds snapshots false_positive median_ms p95_ms samples_per_second".split(),
    )
    report.to_csv(dest / "lag-cost.csv", index=False)
    print(report.round(3).to_string(index=False), flush=True)
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cmd = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x944",
        "-r",
        "10",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "lag.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for start, end in [(10460, 10646), (10706, 10970), (11840, 11966)]:
            cap.set(1, start)
            for f in range(start, end + 1, 6):
                ok, a = cap.read()
                assert ok
                for _ in range(5):
                    cap.grab()
                out = np.full((944, 1280, 3), 22, np.uint8)
                for i, q in enumerate(tables):
                    b = a[:1080, 2240:].copy()
                    for (t, side), line in queues.items():
                        if t == f:
                            cv2.line(
                                b,
                                *((np.array(line) + [80, 0]) * 2),
                                (255, 255, 255),
                                6,
                                16,
                            )
                    for g in q[q.source_frame.eq(f)].itertuples():
                        xy = np.int32(points(g) - [2240, 0])
                        cv2.polylines(b, [xy], False, (130, 245, 75), 10, 16)
                        for p in xy[[0, -1]]:
                            cv2.circle(b, p, 13, (130, 245, 75), -1)
                    x = i % 2 * 640
                    y = i // 2 * 472
                    out[y + 40 : y + 472, x : x + 640] = cv2.resize(b, (640, 432))
                    cv2.putText(
                        out,
                        labels[i] + f"    /    frame {f}    /    centre spans",
                        (x + 12, y + 27),
                        0,
                        0.65,
                        (245, 245, 245),
                        1,
                        16,
                    )
                for _ in range(15 if (f, "outer") in queues else 1):
                    proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


def run_queue_audit():
    from queue_trial import (
        dest,
        points,
        queues,
        negatives,
        np,
        pd,
        cv2,
        repo,
        subprocess,
    )
    from network_queues import inputs, replay, table, FPS, stride, QueueStream
    from continuity_base import clips, Clip
    from junction_evidence import alignment
    from collect import root, clips as windows
    from network_reports import DEST, primary, put, feature, subsection
    from time import perf_counter

    folder = DEST / str(primary) / "map"
    feed = inputs(next(clips("main")))
    extra = root / "run"
    mats = alignment(extra)
    controls = [inputs(Clip(i, extra, seq, mats)) for i, seq in windows.items()]
    sections = {b.key: b for b, _ in QueueStream(0).lanes}
    stats = []
    for policy in ["original", "offset", "staggered"]:
        for lag in [1] if policy != "staggered" else range(3):
            start = perf_counter()
            result, t = replay(feed, lag, policy)
            elapsed = perf_counter() - start
            n = int(lag * FPS // stride)
            q = table(result)
            control = {}
            for sample in controls:
                control.update(replay(sample, lag, policy)[0])
            print(
                policy,
                lag,
                [(r.band, r.ids) for r in q[q.source_frame == 11960].itertuples()],
                flush=True,
            )
            stats.append(
                [
                    policy,
                    lag,
                    n * stride / FPS,
                    len(q),
                    sum(bool(control[f]) for f in negatives),
                    np.median(t),
                    np.percentile(t, 95),
                    len(feed) / elapsed,
                ]
            )
            if policy != "staggered":
                continue
            for stop in (95, 240, 330):
                prefix = feed[:stop]
                blank = [(f, d.iloc[:0], m) for f, d, m in feed[stop:]]
                for sample in [prefix, prefix + blank]:
                    z, _ = replay(sample, lag)
                    assert all(z[f] == result[f] for f, _, _ in prefix[: stop - n])
            assert (q.available_frame - q.source_frame).between(0, n * stride).all()
            q["basis"] = q.band.map(lambda b: sections[b].basis)
            q["span_m"] = q.head_m - q.tail_m
            q["layer"] = f"bounded-{lag}"
            q["boundary_eof"] = (
                q.source_frame + int(2 * FPS // stride) * stride > feed[-1][0]
            )
            q.to_csv(folder / f"bounded-{lag}.csv", index=False, mode="x")
            put(
                folder / f"bounded-{lag}.geojson",
                primary,
                (
                    feature(
                        "centre span",
                        "LineString",
                        subsection(sections[r.band].axis, r.tail_m, r.head_m),
                        **r._asdict(),
                    )
                    for r in q.itertuples(index=False)
                ),
            )
    report = pd.DataFrame(
        stats,
        columns="policy lag max_seconds snapshots false_positive median_ms p95_ms samples_per_second".split(),
    )
    report.to_csv(dest / "intersection-cost.csv", index=False)
    print(report.round(3).to_string(index=False))


def run_queue_evidence():
    from collect import root
    from network_evidence import read, DEST, primary, write
    from network_queues import annotate, groups, eligibility
    from network_base import attach_sections
    from network_reports import evidence, clips, cv2

    cv2.setNumThreads(2)
    k, _ = read(DEST / str(primary))
    attach_sections(k)
    k["same_1m"] = k["same_2m"] = ""
    eligibility(k, retrospective=True)
    annotate(k, groups(k, clearance=1.25))
    checks = evidence(k, next(clips("main")))
    write(checks, root / "queue-trial" / "direct.csv")
    print(len(checks))


def run_queue_transfer():
    from queue_trial import dest, points, np, pd, cv2, repo, subprocess
    from types import SimpleNamespace
    from network_evidence import DEST, primary
    from network_reports import measure, read

    src = DEST / str(primary)
    k, _ = read(src)
    guarded, *_ = measure(
        k, primary, src, offline_checks=pd.read_csv(dest / "direct.csv")
    )
    guarded.to_csv(dest / "guarded.csv", index=False)
    tables = [pd.read_csv(src / "map-offline" / "queues.csv"), guarded]
    windows = [(9908, 10106), (10460, 10646), (10706, 10970), (11186, 11402)]
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    rows = []
    with subprocess.Popen(
        [
            "ffmpeg",
            "-n",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x502",
            "-r",
            "10",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest / "guarded-transfer.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i, (start, end) in enumerate(windows, 1):
            cap.set(1, start)
            for j, q in enumerate(tables):
                g = q[q.source_frame.between(start, end)]
                ids = set(int(x) for ids in g.ids for x in ids.split())
                rows.append(
                    [
                        i,
                        start,
                        end,
                        j,
                        len(g),
                        g.visible_m.count(),
                        g.motion_dispute.sum(),
                        len(ids),
                    ]
                )
            for f in range(start, end + 1, 6):
                ok, a = cap.read()
                assert ok
                for _ in range(5):
                    cap.grab()
                out = np.full((502, 1280, 3), 22, np.uint8)
                for j, q in enumerate(tables):
                    b = a[:1080, 2240:].copy()
                    for g in q[q.source_frame.eq(f)].itertuples():
                        lo, hi = g.body_tail_m, g.body_head_m
                        color = (110, 245, 90)
                        if pd.isna(lo):
                            if pd.notna(g.estimated_m):
                                lo, hi = g.estimated_tail_m, g.estimated_head_m
                                color = (60, 185, 255)
                            else:
                                lo, hi = g.tail_m, g.head_m
                                color = (255, 200, 60)
                        p = points(
                            SimpleNamespace(
                                band=g.band, source_frame=f, tail_m=lo, head_m=hi
                            )
                        )
                        xy = np.int32(p - [2240, 0])
                        cv2.polylines(b, [xy], False, color, 9, 16)
                        for t in xy[[0, -1]]:
                            cv2.circle(b, t, 13, color, -1)
                    out[36:468, 640 * j : 640 * j + 640] = cv2.resize(b, (640, 432))
                    cv2.putText(
                        out,
                        ["Original offline", "Guarded offline"][j]
                        + f"    /    window {i}    /    frame {f}",
                        (640 * j + 12, 24),
                        0,
                        0.6,
                        (245, 245, 245),
                        1,
                        16,
                    )
                cv2.putText(
                    out,
                    "Green: supported ends      Amber: geometry only      Blue: centres only      /      Half speed",
                    (14, 492),
                    0,
                    0.6,
                    (255, 255, 255),
                    1,
                    16,
                )
                proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    df = pd.DataFrame(
        rows, columns="window start end offline groups supported disputed ids".split()
    )
    df.to_csv(dest / "guarded-transfer.csv", index=False)
    print(df.to_string(index=False))
    print(df.groupby("offline").sum())


def run_queue_validation():
    """Check the actual offline export against image marks and hidden direct edges."""
    from queue_trial import dest, points, queues, np, pd, cv2, repo, subprocess
    from network_reports import bracket_edges, KEY, TO_TILE
    from network_evidence import DEST, primary
    from network_base import geometry
    from types import SimpleNamespace

    folder = DEST / str(primary) / "map-offline"
    q = pd.read_csv(folder / "queues.csv")
    samples = pd.read_csv(folder / "samples.csv.gz")
    checks = pd.read_csv(dest / "direct.csv")
    obs = (
        samples.loc[samples.queue, KEY + ["piece", "band"]]
        .merge(checks, on=KEY, validate="1:1")
        .sort_values(["piece", "source_frame"])
    )
    assert len(obs) == q.vehicles.sum()
    assert not q.loc[q.motion_dispute, "visible_m"].notna().any()
    assert q.loc[q.estimated_m.notna(), "estimated_tail_m"].ge(0).all()
    assert (
        q.estimated_head_m.dropna()
        <= q.band.map(lambda b: geometry()[b].length)[q.estimated_m.notna()]
    ).all()
    assert np.allclose(
        q.estimated_head_m - q.estimated_tail_m, q.estimated_m, equal_nan=True
    )
    assert not pd.read_csv(dest / "negatives.csv").groups.any()
    print(q.edge_basis.value_counts())
    audit = pd.read_csv(folder / "endpoint-checks.csv").dropna(subset=["mark_px"])
    print(
        "image marks",
        len(audit),
        audit.new_px.count(),
        (audit.mark_px - audit.new_px).abs().mean(),
        "rectified pixels",
    )
    hidden = []
    for side in ["rear", "front"]:
        col = side + "_m"
        for i in obs.index[obs[col].notna()]:
            # Hold one direct offset out, without seeding from previous imputations.
            series = obs[obs.piece.eq(obs.at[i, "piece"])].copy()
            series.at[i, col] = np.nan
            v = bracket_edges(series, side).at[i]
            hidden.append(
                [
                    obs.at[i, "source_frame"],
                    obs.at[i, "track_id"],
                    side,
                    obs.at[i, col],
                    v,
                ]
            )
    h = pd.DataFrame(hidden, columns=KEY + ["side", "observed", "estimate"])
    h["error"] = (h.observed - h.estimate).abs()
    h.to_csv(dest / "hidden-edges.csv", index=False)
    print("hidden", len(h), h.error.describe(percentiles=[0.5, 0.95]))
    a = audit.merge(h, on=KEY + ["side"], how="inner")
    print(
        "masked image marks",
        a.estimate.count(),
        (a.estimate * TO_TILE - a.mark_px).abs().mean(),
    )
    rows = []

    def endpoints(g):
        return points(
            SimpleNamespace(
                source_frame=g.source_frame,
                band=g.band,
                tail_m=g.estimated_tail_m,
                head_m=g.estimated_head_m,
            )
        )

    for (f, side), line in queues.items():
        g = next(
            q[q.source_frame.eq(f) & q.band.str.endswith("/" + side)]
            .sort_values("span_m", ascending=False)
            .itertuples()
        )
        manual = 2 * np.linalg.norm(np.subtract(*line))
        xy = endpoints(g)
        rows.append(
            [
                f,
                side,
                manual,
                np.linalg.norm(np.subtract(*points(g)[[0, -1]])),
                np.linalg.norm(xy[0] - xy[-1]),
                g.edge_basis,
                g.test,
            ]
        )
    err = pd.DataFrame(
        rows, columns="frame side reference centres estimated basis motion".split()
    )
    print(err.round(1).to_string(index=False))
    print("extent MAE", (err.reference - err.estimated).abs().mean())
    err.to_csv(dest / "extent.csv", index=False)

    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    start = min(f for f, _ in queues) - 60
    cap.set(1, start)
    cmd = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1440x574",
        "-r",
        "15",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "extent.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for f in range(start, max(f for f, _ in queues) + 1, 6):
            ok, raw = cap.read()
            assert ok
            for _ in range(5):
                cap.grab()
            out = np.full((574, 1440, 3), 22, np.uint8)
            marked = any(t == f for t, _ in queues)
            for i in range(2):
                img = raw[:1040, 2200:].copy()
                for (t, side), line in queues.items():
                    if t == f:
                        cv2.line(
                            img,
                            *((np.array(line) + [100, 0]) * 2),
                            (255, 255, 255),
                            7,
                            16,
                        )
                for g in q[q.source_frame.eq(f)].itertuples():
                    if i and not np.isfinite(g.estimated_m):
                        continue
                    xy = np.int32((endpoints(g) if i else points(g)) - [2200, 0])
                    c = (
                        (255, 216, 87)
                        if not i
                        else (90, 230, 110)
                        if g.test == "direct"
                        else (66, 177, 255)
                    )
                    cv2.polylines(img, [xy], False, c, 10, 16)
                    for p in xy[[0, -1]]:
                        cv2.circle(img, p, 13, c, -1, 16)
                x = i * 720
                out[55:512, x : x + 720] = cv2.resize(
                    img, (720, 457), interpolation=cv2.INTER_AREA
                )
                cv2.putText(
                    out,
                    ["Tracking centres", "Body edges"][i] + "   /   frame " + str(f),
                    (x + 18, 36),
                    0,
                    0.8,
                    (255, 255, 255),
                    2,
                    16,
                )
            cv2.putText(
                out,
                "White: manual extent     Green: direct checks passed     Amber: geometry only     No line: insufficient edge evidence",
                (18, 550),
                0,
                0.66,
                (255, 255, 255),
                2,
                16,
            )
            for _ in range(32 if marked else 4):
                proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    cap.release()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "interior_eval": run_interior_eval,
        "intersection_review": run_intersection_review,
        "lag_eval": run_lag_eval,
        "queue_audit": run_queue_audit,
        "queue_evidence": run_queue_evidence,
        "queue_transfer": run_queue_transfer,
        "queue_validation": run_queue_validation,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
