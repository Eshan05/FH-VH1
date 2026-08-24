"""Playback runs: run one study per process; see README for inputs."""


def run_playback_anchor():
    """Optional visual anchors. Reports and trail identities stay on their own data."""
    from playback_review import dest, images, review, examples, challenge, pd, np, cv2, stride, matrices
    from playback_review import FPS
    from continuity_base import save
    from approach_views import W, H

    def link_runs(flow):
        # Carry only a local display reference through directly witnessed
        # handoffs. Stop even on a same-ID edge if either flow test failed.
        runs, ends = [], {}
        for e in flow[flow.accepted].sort_values("frame").itertuples():
            start = e.frame - stride, e.a
            key = e.frame, e.b
            chain = ends.pop(start, None)
            if chain is None:
                chain = [(start, np.zeros(2))]
                runs.append(chain)
            if key in ends:
                raise ValueError("Two sources for one visual point")
            chain.append((key, chain[-1][1] + [e.dx, e.dy]))
            ends[key] = chain
        return [run for run in runs if len({key[1] for key, _ in run}) > 1]

    def anchors(flow, method, by_distance=False):
        table, changes = review()
        table = table.set_index(["source_frame", "track_id"])
        allowed = set(changes)
        rows = []
        for run in link_runs(flow):
            keys, motion = zip(*run)
            t = table.loc[list(keys)]
            xy = t[["x", "y"]].values
            relative = xy - np.array(motion)
            # One of the actual observed points in body coordinates. No
            # averaging of boxes or use of the inspection marks.
            distances = np.linalg.norm(relative[:, None] - relative[None, :], axis=2)
            objective = {"minimax": distances.max, "medoid": distances.sum}[method]
            anchor = int(objective(axis=1).argmin())
            offset = np.tile(relative[anchor], (len(t), 1))
            # Pin measured slow-group centres exactly. A fixed-duration ramp
            # can move backwards on a slow approach. With a distance ramp the
            # correction cannot outrun the vehicle (smoothstep slope <= 1.5).
            fixed = np.flatnonzero(t.queue)
            if len(fixed):
                if by_distance:
                    arc = np.r_[
                        0, np.linalg.norm(np.diff(motion, axis=0), axis=1).cumsum()
                    ]
                    delta = abs(arc[:, None] - arc[fixed])
                    nearest = abs(np.arange(len(t))[:, None] - fixed).argmin(axis=1)
                    scale = 3 * np.linalg.norm(
                        relative[fixed[nearest]] - offset, axis=1
                    )
                    age = np.minimum(
                        1.0, delta[np.arange(len(t)), nearest] / np.maximum(1.0, scale)
                    )
                else:
                    delta = np.arange(len(t))[:, None] - fixed
                    nearest = np.abs(delta).argmin(axis=1)
                    age = np.minimum(1.0, np.min(abs(delta), axis=1) * stride / FPS)
                w = (1.0 - age * age * (3.0 - 2.0 * age))[:, None]
                offset += (relative[fixed[nearest]] - offset) * w
            target = np.asarray(motion) + offset
            target[fixed] = xy[fixed]
            for i, (frame, tag) in enumerate(keys):
                previous = keys[i - 1][1] if i else tag
                handoff = previous != tag
                if handoff and (frame, previous, tag) not in allowed:
                    raise ValueError("Unverified handoff")
                if handoff and (t.queue.iat[i] or t.queue.iat[i - 1]):
                    raise ValueError(
                        "Do not use a display handoff at a queue measurement"
                    )
                rows.append(
                    (
                        frame,
                        tag,
                        t.piece.iat[i],
                        *xy[i],
                        *target[i],
                        handoff,
                        previous,
                        keys[anchor][0],
                    )
                )
        return pd.DataFrame(
            rows, columns="frame tag piece x y ax ay handoff previous reference".split()
        )

    def errors(t):
        marks = []
        for group, crops, name in [
            ("switches", examples(), "body-marks"),
            ("sign", challenge(), "body-challenge-marks"),
        ]:
            m = crops.merge(
                pd.read_csv(dest / (name + ".csv")),
                on=["frame", "pair"],
                validate="one_to_one",
            )
            if len(m) != len(crops):
                raise ValueError("Inspection marks do not match")
            m["body_x"] = m.left + (m.front_x + m.rear_x) / 2
            m["group"] = group
            marks.append(m)
        v = pd.concat(marks).merge(
            t,
            left_on=["frame", "track_id"],
            right_on=["frame", "tag"],
            validate="many_to_one",
        )
        if len(v) != sum(map(len, marks)):
            raise ValueError("Missing check")
        parts = []
        for method in ["x", "medoid", "minimax"]:
            check = (
                v[["group", "pair", "frame", "tag", "body_x", method]]
                .rename(columns={method: "marker_x"})
                .copy()
            )
            check["method"] = method if method != "x" else "measured"
            check["offset"] = check.marker_x - check.body_x
            check["step_error"] = check.groupby(["group", "pair"]).offset.diff()
            parts.append(check)
        return pd.concat(parts)

    def distance_test():
        flow = pd.read_csv(dest / "body-masked.csv")
        first = pd.read_csv(dest / "anchors.csv")
        second = anchors(flow, "minimax", by_distance=True)
        # Do not use an anchor if we introduce a backwards step on either
        # side of the pinned region where optical motion went forwards.
        for name, g in [("time", first), ("arc", second)]:
            print(name, "steps opposing scene motion")
            where = g.set_index(["frame", "tag"])
            t, _ = review()
            pinned = set(
                zip(t.loc[t.queue, "source_frame"], t.loc[t.queue, "track_id"])
            )
            opposing = []
            for r in flow.itertuples():
                a, b = (r.frame - stride, r.a), (r.frame, r.b)
                if (
                    a not in where.index
                    or b not in where.index
                    or (a in pinned and b in pinned)
                ):
                    continue
                u, v = where.loc[[a, b], ["ax", "ay"]].to_numpy()
                if (v - u) @ [r.dx, r.dy] < 0:
                    opposing.append(r.frame)
            print(opposing)
            if name == "arc" and opposing:
                raise ValueError("Display reversal")
        mask = first.handoff | first.handoff.shift(-1, fill_value=False)
        np.testing.assert_allclose(
            first.loc[mask, ["ax", "ay"]], second.loc[mask, ["ax", "ay"]], atol=1.0e-7
        )
        second.to_csv(dest / "anchor-arc.csv", index=False, mode="x")

    def run():
        target = dest / "anchors.csv"
        report = dest / "anchor-checks.csv"
        view = dest / "body-check.jpg"
        if any(path.exists() for path in (target, report, view)):
            raise FileExistsError("Anchor experiment already recorded")
        primary = pd.read_csv(dest / "body-masked.csv")
        primary = primary.sort_values("frame")
        best = anchors(primary, "minimax")
        control = anchors(primary, "medoid")
        tab = best[["frame", "tag", "x"]].assign(minimax=best.ax, medoid=control.ax)
        check = errors(tab)
        print(
            check.assign(step=check.step_error.abs(), loc_error=check.offset.abs())
            .groupby(["group", "method"])[["loc_error", "step"]]
            .agg(["count", "median", "mean", "max"])
            .round(2)
            .to_string()
        )
        print(
            "Patches",
            len(best),
            "handoffs",
            best.handoff.sum(),
            "references",
            best.reference.unique(),
        )
        print(
            "minimax vs measured maximum change:",
            np.hypot(best.ax - best.x, best.ay - best.y).max(),
        )
        sample = best.iloc[
            np.linspace(0, len(best) - 1, 16).round().astype(int)
        ].set_index("frame")
        mats = matrices()
        tiles = []
        for f, raw in images(sample.index):
            x, y, ax, ay = sample.loc[f, ["x", "y", "ax", "ay"]].round().astype(int)
            im = cv2.warpPerspective(raw, mats[f], (W, H))
            cv2.circle(im, (x, y), 7, (30, 40, 230), 2, 16)
            cv2.circle(im, (ax, ay), 7, (31, 41, 32), -1, 16)
            cv2.circle(im, (ax, ay), 5, (104, 248, 160), -1, 16)
            tile = im[ay - 51 : ay + 51, ax - 155 : ax + 155]
            cv2.putText(tile, str(f), (5, 15), 0, 0.41, (30, 30, 30), 3, 16)
            cv2.putText(tile, str(f), (5, 15), 0, 0.41, (245, 245, 245), 1, 16)
            tiles.append(tile)
        save(
            view,
            np.vstack([np.hstack(tiles[n : n + 4]) for n in range(0, len(tiles), 4)]),
        )
        best.to_csv(target, index=False, mode="x")
        check.to_csv(report, index=False, mode="x")

    import sys

    cv2.setNumThreads(2)
    distance_test() if "--arc" in sys.argv else run()


def run_playback_metrics():
    """Playback ablation. A pixel transition is not an ID error or a flicker score."""
    import sys
    from playback_review import cv2, np, pd, Road, src, dest, positions, select, MINT, BLUE, GOLD, line, stride, FPS, pixels
    from continuity_render import Overlay, OVERVIEW_W as W

    def colour(r):
        return MINT if pd.notna(r.outcome) else BLUE

    def old_plot(display, overlay, f):
        chart = display.base.copy()
        overlay.draw(chart, f, colour, 13, True)
        for pts in display.groups[f]:
            line(chart, pts, GOLD, 4)
            for xy in pts[[0, -1]]:
                cv2.circle(chart, tuple(xy), 4, GOLD, -1, 16)
        return chart

    def gray(pic):
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)

    def charts(file, n):
        cap = cv2.VideoCapture(str(file))
        try:
            for _ in range(n):
                ok, frame = cap.read()
                if not ok or frame.shape != (1000, W, 3):
                    raise IOError(file)
                yield gray(frame[629:867])
            if cap.read()[0]:
                raise ValueError("Unexpected extra video frames")
        finally:
            cap.release()

    def record(base, stream, level, name, f, img, last, rows):
        # Measure the size of large map changes and the loss of bright ink
        # back to the bare map. Dim pixels are reported, not counted as hidden.
        level_name = (stream, level, name)
        bright = cv2.subtract(img, base)
        if level_name in last:
            old, old_bright = last[level_name]
            delta = cv2.absdiff(img, old)
            rows.append(
                (
                    *level_name,
                    f,
                    int((delta >= 40).sum()),
                    int((delta >= 80).sum()),
                    int(((old_bright >= 70) & (bright < 20)).sum()),
                    int((bright >= 70).sum()),
                    int((bright >= 25).sum()),
                )
            )
        last[level_name] = img, bright

    def experiment(name="road"):
        dest_file = dest / (name + "-transitions.csv")
        if dest_file.exists():
            raise FileExistsError(dest_file)
        cv2.setNumThreads(2)
        display = Road()
        old = display.old
        base = gray(old.base)
        context = Overlay(select(positions(), "map"), old.geo, W, len(base))
        rows, last = [], {}
        frames = old.c.frames
        previous = charts(src / "road.mp4", len(frames))
        current = charts(dest / (name + ".mp4"), frames[-1] - frames[0] + 1)
        for n, after in enumerate(current):
            f = frames[0] + n
            if n % stride == 0:
                before = next(previous)
                if name == "road":
                    for label, pic in [
                        ("original", old_plot(old, old.allmap, f)),
                        ("context", old_plot(old, context, f)),
                        ("controls", display.chart(f, 0)),
                    ]:
                        record(
                            base,
                            "uncompressed",
                            "sample",
                            label,
                            f,
                            gray(pic),
                            last,
                            rows,
                        )
                for label, pic in [("original", before), (name, after)]:
                    record(base, "encoded", "sample", label, f, pic, last, rows)
            for label, pic in [("original", before), (name, after)]:
                record(base, "encoded", "native", label, f, pic, last, rows)
        if next(previous, None) is not None:
            raise ValueError("Source mismatch")
        out = pd.DataFrame(
            rows,
            columns="source clock display frame step40 step80 clear bright lit".split(),
        )
        out.to_csv(dest_file, index=False, mode="x")
        for k, a in out.groupby(["source", "clock", "display"]):
            print(
                *k,
                len(a),
                "step40/step80/clear (p95; max) and bright/lit (medians)",
                a[["step40", "step80", "clear"]]
                .quantile([0.95, 1.0])
                .round()
                .astype(int)
                .values.tolist(),
                a[["bright", "lit"]].median().astype(int).to_list(),
            )
        print(
            out.query("source=='encoded' and clock=='sample' and display=='original'")
            .nlargest(5, "clear")
            .to_string(index=False)
        )

    def decode(name, count, w, h):
        cap = cv2.VideoCapture(str(dest / (name + ".mp4")))
        try:
            if not cap.isOpened() or abs(cap.get(5) - FPS) > 0.0001:
                raise ValueError(f"Check the fps for {name}")
            for j in range(count):
                ok, im = cap.read()
                if not ok or im.shape != (h, w, 3) or im[::12, ::12].std() < 10:
                    raise ValueError(f"Bad {name} image at {j}")
                yield j, im
            if cap.read()[0]:
                raise ValueError("Unexpected extra frames")
            print(name, count, "decoded")
        finally:
            cap.release()

    def inspect():
        from playback_review import SCENES

        cv2.setNumThreads(2)
        old = Road().old
        a = pd.read_csv(dest / "anchor-arc.csv")
        data = positions()
        lookup = {(r.source_frame, r.track_id): r.Index for r in data.itertuples()}
        for r in a.itertuples():
            data.loc[lookup[r.frame, r.tag], ["x", "y"]] = [r.ax, r.ay]
        checks, seen = {}, {}
        for panel, view, y in [
            ("left", old.close, 62),
            ("entry", old.whole, 335),
            ("map", old.geo, 629),
        ]:
            t = select(data, panel)
            checks[panel] = {
                f: pixels(view, g[["x", "y"]].values) + [0, y]
                for f, g in t[t.current].groupby("source_frame")
            }
            seen[panel] = [0, 0]
        # Codec sanity check only: look for blue/mint chroma close to the
        # expected printed centres, not for evidence of tracking correctness.
        n = old.c.frames[-1] - old.c.frames[0] + 1
        for j, im in decode("stable", n, W, 1000):
            if j % stride:
                continue
            for panel, times in checks.items():
                for x, y in times.get(old.c.frames[0] + j, []):
                    b, g, r = cv2.split(im[y - 3 : y + 4, x - 3 : x + 4])
                    seen[panel][0] += int(cv2.subtract(cv2.min(b, g), r).max() >= 35)
                    seen[panel][1] += 1
        print("Near expected centres, coloured / total:", seen)
        total = pd.read_csv(src / "chapters.csv").samples.sum() * stride
        for name, count, w, h in [
            ("road", n, W, 1000),
            ("queues", n, W, 900),
            ("cases", total, 1504, 820),
        ]:
            for j, im in decode(name, count, w, h):
                pass
        # Compare each edit's start, interior and end against both video files.
        before = cv2.VideoCapture(str(src / "road.mp4"))
        after = cv2.VideoCapture(str(dest / "stable.mp4"))
        start, count, probes = old.c.frames[0], 0, {}
        for lo, hi, x, m, *_ in SCENES:
            for i in [0, (hi - lo) // 2, hi - lo - 1]:
                probes[count + i] = lo - start + i, x, m
            count += hi - lo
        errors = []
        try:
            for j, im in decode("compare", count, 1568, 540):
                if j not in probes:
                    continue
                frame, x, m = probes[j]
                for cap, index, left in [
                    (before, frame // stride, 10),
                    (after, frame, 790),
                ]:
                    cap.set(1, index)
                    ok, z = cap.read()
                    if not ok:
                        raise IOError(index)
                    for y, h, top, start_x in [(59, 199, 74, x), (269, 196, 671, m)]:
                        reference = z[top : top + h, start_x : start_x + 768]
                        errors.append(
                            cv2.absdiff(
                                im[y : y + h, left : left + 768], reference
                            ).mean()
                        )
        finally:
            before.release()
            after.release()
        print(
            "Matched crops", len(errors), "maximum mean channel difference", max(errors)
        )
        if max(errors) > 5:
            raise ValueError("Comparison does not match its inputs")

    if "--verify" in sys.argv:
        inspect()
    else:
        experiment(*sys.argv[1:])


def run_playback_probes():
    """Review positions midway between analysis times on the original images."""
    from collections import defaultdict
    import sys
    from continuity_base import images, window, save
    from playback_review import dest, positions, frame_mask, matrices, stride, pd, cv2, np

    def picks():
        k = positions()
        k["next_x"] = k.groupby("piece").x.shift(-1)
        k["next_y"] = k.groupby("piece").y.shift(-1)
        k["speed"] = np.hypot(k.next_x - k.x, k.next_y - k.y)
        k = k[frame_mask(k, "map") & k.speed.notna()].copy()
        # Different subjects over early/middle/late thirds. Include fast vehicles
        # and abrupt changes of speed; choose before viewing any test image.
        k["change"] = k.groupby("piece").speed.diff().abs()
        large = k.class_name.isin(["car", "bus", "van", "truck"])
        two = k.class_name.eq("motorcycle")
        kinds = {
            "entry": k.link.eq("NW-E") & large,
            "rider": k.link.eq("NW-E") & two,
            "west": k.link.eq("NW-W") & large,
            "other end": k.link.isin(["SE-E", "SE-W"]) & two,
            "junction": k.movement.notna() & k.link.isna(),
            "change": large | two,
        }
        selected = []
        for frames in np.array_split(np.sort(k.source_frame.unique()), 3):
            for name, scope in kinds.items():
                pool = k[
                    scope
                    & k.source_frame.isin(frames)
                    & ~k.track_id.isin([a.track_id for a in selected])
                ]
                col = "change" if name == "change" else "speed"
                q = pool.loc[pool[col].idxmax()].copy()
                q["kind"] = name
                q["index"] = len(selected) + 1
                q["left"] = 40 * round(q.x / 40) - 120
                q["top"] = 40 * round(q.y / 40) - 60
                selected.append(q)
        return pd.DataFrame(selected)

    def inspect():
        mats = matrices()
        picks_table = picks()
        todo = defaultdict(list)
        canvas = np.full((18, 146, 558, 3), 21, "uint8")
        for i, r in enumerate(picks_table.itertuples()):
            for offset in (0, stride // 2):
                todo[r.source_frame + offset].append((i, r, offset))
        for f, image in images(todo):
            for i, r, offset in todo[f]:
                board = canvas[i]
                x0 = 62 if not offset else 318
                board[:120, x0 : x0 + 240] = cv2.warpPerspective(
                    image, window(r.left, r.top) @ mats[f], (240, 120)
                )
                if not offset:
                    cv2.circle(
                        board,
                        (x0 + round(r.x - r.left), round(r.y - r.top)),
                        6,
                        (0, 228, 255),
                        2,
                        16,
                    )
                    cv2.putText(
                        board, str(i + 1), (10, 48), 0, 0.6, (245, 245, 245), 1, 16
                    )
                    cv2.putText(
                        board, str(f + 3), (2, 84), 0, 0.43, (173, 186, 193), 1, 16
                    )
                else:
                    for u in range(0, 240, 10):
                        cv2.line(
                            board,
                            (x0 + u, 118),
                            (x0 + u, 127 if u % 40 == 0 else 122),
                            (198, 190, 175),
                            1,
                        )
                        if not u % 40:
                            cv2.putText(
                                board,
                                str(u),
                                (x0 + max(0, u - 9), 141),
                                0,
                                0.39,
                                (228, 228, 228),
                                1,
                                16,
                            )
                    for v in range(0, 120, 10):
                        cv2.line(
                            board,
                            (x0 - 7 if v % 20 == 0 else x0 - 3, v),
                            (x0 + 1, v),
                            (20, 215, 233),
                            1,
                        )
                        cv2.line(
                            board,
                            (x0 + 232 if v % 20 == 0 else x0 + 236, v),
                            (x0 + 239, v),
                            (20, 215, 233),
                            1,
                        )
        for n in range(3):
            save(dest / f"probes-{n + 1}.png", np.vstack(canvas[n * 6 : n * 6 + 6]))

    def compare():
        q = picks()
        m = pd.read_csv(dest / "marks.csv")
        if m.number.tolist() != q["index"].tolist():
            raise ValueError("Probe order changed")
        q["mark_x"] = m.x.values + q.left
        q["mark_y"] = m.y.values + q.top
        for mode, t in [("hold", 0), ("move", 0.5)]:
            q[mode] = np.hypot(
                q.x + (q.next_x - q.x) * t - q.mark_x,
                q.y + (q.next_y - q.y) * t - q.mark_y,
            )
        cols = [
            "index",
            "kind",
            "source_frame",
            "track_id",
            "class_name",
            "x",
            "y",
            "next_x",
            "next_y",
            "mark_x",
            "mark_y",
            "hold",
            "move",
        ]
        q[cols].to_csv(dest / "midpoints.csv", index=False, mode="x")
        print(
            q[["index", "kind", "track_id", "hold", "move"]]
            .round(1)
            .to_string(index=False)
        )
        print(q[["hold", "move"]].agg(["count", "median", "max"]))

    cv2.setNumThreads(2)
    {"inspect": inspect, "compare": compare}[sys.argv[1]]()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "playback_anchor": run_playback_anchor,
        "playback_metrics": run_playback_metrics,
        "playback_probes": run_playback_probes,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
