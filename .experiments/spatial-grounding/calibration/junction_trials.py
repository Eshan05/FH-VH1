"""Junction trials: run one study per process; see README for inputs."""


def run_junction_audit():
    """Keep the four old exclusions separate. Re-detections are labelled in all exports."""
    import json
    import sys
    from junction_geometry import original
    from junction_evidence import here, other, dataset
    from junction_geometry import line, feature, TO_EN, transform, cal
    from junction_evidence import stride
    from junction_video import (
        np,
        pd,
        cv2,
        images,
        stabilization,
        from_frame,
        scene,
        frame_transform,
        save,
        movie,
        dest,
        TOP,
        VH,
        W,
        H,
        RATE,
        TEAL,
        GOLD,
        INK,
        SKY,
        BG,
        LIGHT,
        titles,
        text,
        dashboard,
        pixels,
    )
    from junction_geometry import out, S, T
    from junction_evidence import compare, original_lines
    from junction_evidence import Passage

    def audit():
        k, dt, _ = original()
        m = pd.read_csv(out / "movements.csv")
        table = pd.read_csv(here / "results.csv")
        table = table[table["sample"].eq("gap") & table.trial.eq("actual")]
        exits = pd.read_csv(dest / "exit.csv")
        gallery = original_lines()
        features, decisions, samples = [], [], []
        for r in m[m.model.eq("road") & ~m.counted].itertuples():
            p = k[
                k.path_id.eq(r.path_id)
                & k.source_frame.between(r.entry_frame, r.exit_frame)
            ][["source_frame", "track_id", "path_id", "piece", "x", "y"]].copy()
            p["source"] = "original"
            z = table[table.track_id.eq(r.track_id)]
            why = "no independent exit"
            if r.status == "gap":
                times = set(range(r.entry_frame, r.exit_frame + 1, dt)) - set(
                    p.source_frame
                )
                if times != set(z.source_frame) or not times:
                    raise ValueError("Missing frame list changed")
                allow = z.accepted.all()
                why = "new detections" if allow else "weak detections only"
                if allow:
                    append = z[["source_frame", "track_id", "x", "y", "score"]].assign(
                        source="redetected", path_id=r.path_id, piece=np.nan
                    )
                    p = pd.concat([p, append], ignore_index=True).sort_values(
                        "source_frame"
                    )
            else:
                corroboration = exits[
                    exits["clip"].ne("main") & exits.direction.eq("out")
                ]
                allow = (
                    len(corroboration) > 0
                    and corroboration.movement.eq(r.movement).all()
                )
                if allow:
                    why = "separate exit heading"
            details = dict(
                track_id=int(r.track_id),
                path_id=int(r.path_id),
                origin=r.origin,
                destination=r.destination,
                entry_frame=int(r.entry_frame),
                exit_frame=int(r.exit_frame),
                old_status=r.status,
                additional_basis=why,
                originally_counted=False,
            )
            vote = {}
            if allow:
                if (p.source_frame.diff().dropna() != dt).any():
                    raise ValueError("Gap in evidence")
                probe = Passage(
                    "supplement", -1, r.track_id, r.origin, r.destination, p
                )
                (middle,) = [
                    row for row in compare(probe, gallery) if row["cut"] == 0.2
                ]
                vote = dict(
                    nearest=middle["nearest"],
                    shape_clear=bool(middle["resolved"]),
                    shape_agrees=bool(middle["correct"]),
                )
                features.append(line(p, "supplementary evidence", **details, **vote))
                samples.append(p)
                for item in z.itertuples():
                    xy = transform(TO_EN, np.array([[item.x, item.y]]))[0]
                    features.append(
                        feature(
                            "new source detection",
                            "Point",
                            xy,
                            track_id=int(r.track_id),
                            source_frame=int(item.source_frame),
                            score=float(item.score),
                        )
                    )
            decisions.append(dict(**details, additional_passage=bool(allow), **vote))
        data = pd.DataFrame(decisions)
        print(data.to_string(index=False))
        data.to_csv(dest / "exclusion-audit.csv", index=False)
        frames = pd.concat(samples, ignore_index=True)
        frames["piece"] = frames.piece.astype("Int64")
        frames.to_csv(dest / "supplement.csv", index=False, float_format="%.8f")
        layer = dict(
            type="FeatureCollection",
            calibration=cal,
            name="Separate checks, outside original 30",
            attribution=json.loads((out / "network.geojson").read_text())[
                "attribution"
            ],
            features=features,
        )
        (dest / "supplement.geojson").write_text(
            json.dumps(layer, allow_nan=False, separators=(",", ":"))
        )

    def panels(folder=here):
        z = pd.read_csv(folder / "results.csv")
        rows = pd.read_csv(folder / "cases.csv")
        if folder == other:
            # Surface every abstention plus the least accurate accepted position.
            actual = z[z.trial.eq("actual")]
            worst = actual[actual.accepted].nlargest(1, "heldout_error_px")
            missed = actual[~actual.accepted | actual.case.isin(worst.case)]
        else:
            missed = z[
                z["sample"].eq("gap")
                | z.case.isin(z[z.trial.eq("swapped") & z.whole].case)
            ]
        rows = rows[rows.case.isin(missed.case) & rows.trial.eq("actual")].sort_values(
            "first"
        )
        width, height = 328, 214
        board = np.full((len(rows) * (height + 34), 4 * width, 3), BG, "uint8")
        labels = []
        mats = dataset(folder)[1] if folder == other else stabilization()
        for i, r in enumerate(rows.itertuples()):
            mid = [(r.x0 + r.x1) * 0.5, (r.y0 + r.y1) * 0.5]
            mat = np.array(
                [
                    [2, 0, width / 2 - 2 * mid[0]],
                    [0, 2, height / 2 - 2 * mid[1]],
                    [0, 0, 1.0],
                ]
            )
            times = [r.first, *range(r.first + stride, r.last, stride), r.last]
            if len(times) == 3:
                times.append(r.last + stride)
            for j, (f, raw) in enumerate(images(times)):
                x, y = width * j, (height + 34) * i
                board[y + 34 : y + 34 + height, x : x + width] = cv2.warpPerspective(
                    raw, mat @ S @ T @ mats[f], (width, height)
                )
                hold = r.first < f < r.last
                status = (
                    ("Missing" if r.sample == "gap" else "Masked")
                    if hold
                    else "Context"
                )
                if hold and folder == other:
                    sample = missed[
                        missed.case.eq(r.case) & missed.source_frame.eq(f)
                    ].iloc[0]
                    status = (
                        f"Kept   {sample.heldout_error_px:.1f} px"
                        if sample.accepted
                        else "Withheld"
                    )
                labels.extend(
                    [
                        text(x + 9, y + 17, f"ID {r.track_id}    {f}", 17, INK),
                        text(
                            x + width - 10,
                            y + 17,
                            status,
                            16,
                            GOLD if hold else LIGHT,
                            "rm",
                        ),
                    ]
                )
        titles(board, labels)
        save(folder / ("heldout-issues.jpg" if folder == other else "gaps.jpg"), board)

    def render(preview):
        k, _, _ = original()
        mats = stabilization()
        t = pd.read_csv(here / "results.csv")
        t = t[t["sample"].eq("gap") & t.trial.eq("actual")]
        enc = None if preview else movie(dest / "gaps.mp4", W, H, RATE)
        records, n = [], 0
        try:
            for track, g in t.groupby("track_id", sort=False):
                g = g.sort_values("source_frame")
                a, b = g.source_frame.iloc[[0, -1]]
                old = k[
                    k.track_id.eq(track)
                    & k.source_frame.between(a - 12 * stride, b + 12 * stride)
                ]
                complete = g.accepted.all()
                if complete:
                    raw_points = pd.concat(
                        [
                            old[["source_frame", "track_id", "x", "y"]],
                            g[["source_frame", "track_id", "x", "y"]],
                        ]
                    )
                    traces = [from_frame(raw_points, TEAL)]
                else:
                    traces = [from_frame(q, SKY) for _, q in old.groupby("piece")]
                xy = old[["x", "y"]].values
                mid = (xy.min(axis=0) + xy.max(axis=0)) * 0.5
                dx, dy = np.ptp(xy, axis=0)
                mat = frame_transform(*mid, max(430, dx + 155, (dy + 115) * W / VH))
                begin, end = old.source_frame.iloc[[0, -1]]
                start = n
                for f, raw in images(
                    list(g.source_frame) if preview else range(begin, end + 1, RATE)
                ):
                    im = scene(raw, mats[f], mat)
                    view = im[TOP : TOP + VH]
                    for tr in traces:
                        tr.render(view, f, mat, True)
                    for rec in g.itertuples():
                        if f >= rec.source_frame and (
                            complete or f == rec.source_frame
                        ):
                            pixel = pixels(mat, [[rec.x, rec.y]])[0]
                            cv2.circle(view, pixel, 12, BG, 6, 16)
                            cv2.circle(view, pixel, 12, GOLD, 3, 16)
                    status = "New detection" if complete else "Below threshold"
                    dashboard(
                        im,
                        f"Gap check    /    Track {track}",
                        "Source frame " + str(f),
                        f,
                        [
                            (
                                "Missing at",
                                " + ".join(str(t) for t in g.source_frame),
                                GOLD,
                            ),
                            (
                                "Detector score",
                                " + ".join(f"{s:.3f}" for s in g.score),
                                INK,
                            ),
                            ("Image evidence", status, TEAL if complete else GOLD),
                            (
                                "Supplement only",
                                "Supported" if complete else "Left open",
                                TEAL if complete else GOLD,
                            ),
                        ],
                    )
                    if preview:
                        save(here / f"frame-{f}.jpg", im)
                    else:
                        enc.stdin.write(im.tobytes())
                    n += 1
                records.append([track, begin, f, start, n - start])
        finally:
            if enc:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("Gap encoder")
        if not preview:
            pd.DataFrame(
                records, columns="track_id first last offset frames".split()
            ).to_csv(dest / "gaps.csv", index=False)

    cv2.setNumThreads(2)
    if "--video" in sys.argv:
        render(False)
    elif "--diagnostics" in sys.argv:
        panels(other)
    else:
        audit()
        panels()
        render(True)


def run_junction_review():
    """Raw time-transfer contact sheets. Show the same locations without predicted labels."""
    from collections import defaultdict
    from junction_geometry import np, cv2, save, images, plane, titles, text, BG, INK, LIGHT, box
    from junction_evidence import new_lines, distance
    from junction_evidence import alignment, extra, stress, returns

    W, H = 218, 144

    def review(folder=extra):
        rows = list(new_lines(None if folder == extra else folder))
        groups = defaultdict(list)
        for i, z in enumerate(rows):
            d = distance(z.line)
            ids = np.abs(np.linspace(0, d[-1], 5)[:, None] - d[None, :]).argmin(axis=1)
            for j, (u, v) in enumerate(z.line[ids]):
                f = int(z.path.source_frame.iloc[ids[j]])
                groups[f].append((i, j, round(u) - box[0], round(v) - box[1]))
        boards = {
            n: np.full((min(6, len(rows) - n * 6) * (H + 26), 5 * W, 3), BG, "uint8")
            for n in range((len(rows) + 5) // 6)
        }
        mats = alignment(folder)
        labels = defaultdict(list)
        for f, raw in images(groups):
            im = plane(raw, mats[f])
            for i, j, x, y in groups[f]:
                n, a = divmod(i, 6)
                top, left = a * (H + 26), j * W
                boards[n][top + 26 : top + 26 + H, left : left + W] = im[
                    y - H // 2 : y + H // 2, x - W // 2 : x + W // 2
                ]
                labels[n].extend(
                    [
                        text(
                            left + 6,
                            top + 12,
                            f"{rows[i].clip}s    {rows[i].track}",
                            14,
                            INK,
                        ),
                        text(left + W - 8, top + 12, str(f), 13, LIGHT, "rm"),
                    ]
                )
        for n, im in boards.items():
            titles(im, labels[n])
            save(folder / f"traversals-{n + 1}.jpg", im)
        print(folder, len(rows))

    import sys

    cv2.setNumThreads(2)
    if "--returns" in sys.argv:
        review(returns)
    else:
        review()
        review(stress)


def run_junction_verify():
    """Inter-frame inspection; no relinking and no edits to detector positions."""
    from collections import defaultdict

    from junction_geometry import original
    from junction_geometry import flow_points, continue_flow, displacement
    from junction_geometry import cv2, np, pd, images, stabilization, dest, plane, box, save, BG, titles, text, INK, LIGHT

    CW, CH, HEAD = 218, 144, 26
    COLS = ["entry", "early", "middle", "late", "exit"]

    def windows(k, stride, visits):
        # Inspect centre of the four endpoint observations, and the nearest three
        # arclength quartiles. Every still falls between observations.
        samples = []
        for row, ev in enumerate(visits.itertuples()):
            g = k[
                k.piece.eq(ev.piece)
                & k.source_frame.between(
                    ev.entry_frame - stride * 3, ev.exit_frame + stride * 3
                )
            ]
            z = g[g.source_frame.between(ev.entry_frame, ev.exit_frame)]
            if g.source_frame.diff().dropna().ne(stride).any() or len(g) != len(z) + 6:
                raise ValueError("Missing four-point endpoint")
            d = np.r_[
                0,
                np.cumsum(
                    np.linalg.norm(np.diff(z[["x", "y"]].values, axis=0), axis=1)
                ),
            ]
            ii = np.searchsorted(d, d[-1] * np.array([0.25, 0.5, 0.75])) - 1
            for col, j in enumerate([1, *(ii + 3), len(g) - 3]):
                part = g.iloc[j : j + 2]
                pos = part[["x", "y"]].mean().values
                mid = int(part.source_frame.iloc[0] + stride // 2)
                # The identity determines the crop only. No box, side or split is drawn.
                cx, cy = np.rint(pos).astype(int)
                samples.append(
                    [row, col, ev.track_id, ev.piece, mid, cx - CW // 2, cy - CH // 2]
                )
            yield ev, g, samples[-5:]

    def carry(start, buf, g, dt, rows):
        # Seed once at t; the next tracker position is used only for scoring.
        seeds, ends = [], []
        for r in g.itertuples():
            x, y = r.x - box[0], r.y - box[1]
            w = 9 if r.class_name == "motorcycle" else 14
            seeds.append(flow_points(buf[0], x, y, w, w))
            ends.append(len(seeds[-1]))
        p = np.concatenate(seeds, axis=0)
        q = p.copy()
        valid = np.ones(len(p), bool)
        for a, b in zip(buf, buf[1:]):
            if not valid.any():
                break
            nxt, ok = continue_flow(a, b, q[valid])
            q[valid] = nxt
            valid[valid] = ok
        u = 0
        for r, n in zip(g.itertuples(), ends):
            pick = slice(u, u + n)
            dx, dy, hits = displacement(p[pick], q[pick], valid[pick])
            error = np.hypot(r.dx - dx, r.dy - dy)
            rows.append(
                [
                    r.track_id,
                    r.piece,
                    start,
                    start + dt,
                    r.phase,
                    r.class_name,
                    r.x,
                    r.y,
                    r.dx,
                    r.dy,
                    dx,
                    dy,
                    hits,
                    error,
                ]
            )
            u += n

    def review():
        k, stride, visits = original()
        flows, records, plan = [], [], []
        sheets = defaultdict(lambda: np.full(((CH + HEAD) * 6, 5 * CW, 3), BG, "uint8"))
        labels = defaultdict(list)
        for e, g, samples in windows(k, stride, visits):
            plan.extend(samples)
            g = g.copy()
            g[["dx", "dy"]] = g[["x", "y"]].shift(-1).values - g[["x", "y"]].values
            g["phase"] = np.select(
                [g.source_frame < e.entry_frame, g.source_frame >= e.exit_frame],
                ["entry", "exit"],
                "crossing",
            )
            records.append(g.iloc[:-1])
        q = pd.concat(records, ignore_index=True)
        table = pd.DataFrame(
            plan, columns="row col track_id piece source_frame left top".split()
        )
        table.to_csv(dest / "inspection-frames.csv", index=False)
        intervals = {f: h for f, h in q.groupby("source_frame")}
        mat = stabilization()
        start, stop = q.source_frame.min(), q.source_frame.max() + stride
        buf = []
        for f, raw in images(range(start, stop + 1)):
            im = plane(raw, mat[f])
            for r in table[table.source_frame.eq(f)].itertuples():
                a, b = r.left - box[0], r.top - box[1]
                page, slot = divmod(r.row, 6)
                y, x = slot * (CH + HEAD), r.col * CW
                tile = im[b : b + CH, a : a + CW]
                sheets[page][y + HEAD : y + HEAD + CH, x : x + CW] = tile
                labels[page] += [
                    text(x + 6, y + 12, f"{r.track_id}   {COLS[r.col]}", 14, INK),
                    text(x + CW - 8, y + 12, str(f), 13, LIGHT, "rm"),
                ]
            buf.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            if len(buf) == stride + 1:
                if f - stride in intervals:
                    carry(f - stride, buf, intervals[f - stride], stride, flows)
                buf = buf[-1:]
        for page, sheet in sheets.items():
            titles(sheet, labels[page])
            save(dest / f"evidence-{page + 1}.jpg", sheet)
        data = pd.DataFrame(
            flows,
            columns=(
                "track_id piece source_frame next_frame phase class_name x y "
                "dx dy flow_dx flow_dy points disagreement_px"
            ).split(),
        )
        if len(data) != len(q):
            raise ValueError("Incomplete check")
        data.to_csv(dest / "motion-check.csv", index=False, float_format="%.5f")
        h = data.groupby("phase").disagreement_px
        print(h.agg(["size", "count", "median", "max"]))
        print(
            "Review:",
            data[data.disagreement_px.gt(8)].groupby("track_id").size().to_dict(),
        )

    cv2.setNumThreads(2)
    review()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "junction_audit": run_junction_audit,
        "junction_review": run_junction_review,
        "junction_verify": run_junction_verify,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
