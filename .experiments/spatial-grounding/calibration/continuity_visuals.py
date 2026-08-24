"""Continuity visuals: run one study per process; see README for inputs."""


def run_continuity_bridge():
    """Raw video follow-up on every longer motion candidate and held positions."""
    import sys
    from continuity_base import read, score, optical, detect, proposals, clips, out
    from continuity_base import pd, np, cv2, stride

    trial = out / "bridge"

    def tasks():
        natural = pd.read_csv(out / "long" / "natural.csv")
        rows = []
        gaps = sorted(natural.gap.unique())
        n = 0
        for j, c in enumerate(clips()):
            t = read(c)
            t = t[t.class_name.ne("motorcycle")]
            events = []
            for z in natural[natural["clip"] == c.name].itertuples():
                p = t[t.track_id.eq(z.a) & t.source_frame.eq(z.end)].iloc[0]
                q = t[t.track_id.eq(z.b) & t.source_frame.eq(z.start)].iloc[0]
                events.append(("gap", p, q))
            if j > 0:
                # Test the longest straight-line displacement among continuous
                # big-body pieces; independent of recovery and the visual marks.
                gapsize = gaps[(j - 1) % len(gaps)]
                candidates = []
                for _, v in t.groupby("piece"):
                    if len(v) < gapsize + 10:
                        continue
                    i = (len(v) - gapsize) // 2
                    p, q = v.iloc[i - 1], v.iloc[i + gapsize]
                    d = np.hypot(p.x - q.x, p.y - q.y)
                    if d <= 240:
                        candidates.append((d, p, q))
                _, p, q = max(candidates, key=lambda item: item[0])
                events.append(("hidden", p, q))
            for sample, p, q in events:
                opts = t[
                    t.source_frame.eq(q.source_frame)
                    & ~t.track_id.isin([p.track_id, q.track_id])
                ]
                ix = np.hypot(opts.x - q.x, opts.y - q.y).idxmin()
                for test, v in [("actual", q), ("swapped", opts.loc[ix])]:
                    rows.append(
                        dict(
                            clip=c.name,
                            case=n,
                            sample=sample,
                            trial=test,
                            track_id=p.track_id,
                            first=p.source_frame,
                            last=q.source_frame,
                            vehicle="four",
                            missing=(q.source_frame - p.source_frame) // stride - 1,
                            x0=p.x,
                            y0=p.y,
                            x1=v.x,
                            y1=v.y,
                            next_id=v.track_id,
                        )
                    )
                n += 1
        return pd.DataFrame(rows)

    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    target = trial / "cases.csv"
    if not target.exists():
        tasks().to_csv(target, index=False)
    q = pd.read_csv(target)
    if "flow" in sys.argv:
        if not (trial / "cached.csv").exists():
            proposals(q, trial)
        if not (trial / "carry.csv").exists():
            optical(q, trial)
        score(q, False, trial)
    if "retile" in sys.argv:
        if not (trial / "proposals.csv").exists():
            detect(
                trial, matrices={f: mat for c in clips() for f, mat in c.mats.items()}
            )
        score(q, True, trial)


def run_continuity_optical():
    """Test flow-only estimates independently of rescued boxes, with two endpoint patches."""
    from collections import defaultdict
    from continuity_base import clips, out, cv2, np, pd, window, images
    from continuity_match import witness, R, SIDE
    from continuity_base import read, LIMIT, score

    trial = out / "optical"

    def inspect(folder, limit=LIMIT):
        suffix = "" if limit == LIMIT else f"-{limit}"
        d = pd.read_csv(folder / f"retile{suffix}-decisions.csv")
        t = d[(d.delta <= limit / 2) & (d.na >= 4) & (d.nb >= 4)].copy()
        t["cx"], t["cy"] = (t.ax + t.bx) / 2, (t.ay + t.by) / 2
        crops = defaultdict(list)
        for z in t.itertuples():
            crops[z.first].append((z.Index, 0, z.x0, z.y0))
            crops[z.source_frame].append((z.Index, 1, z.cx, z.cy))
            crops[z.last].append((z.Index, 2, z.x1, z.y1))
        observed = {f: p for c in clips() for f, p in read(c).groupby("source_frame")}
        matrices = {f: c.matrix(f) for c in clips() for f in c.frames}
        views = {}
        for f, raw in images(crops):
            for index, order, x, y in crops[f]:
                views[index, order] = cv2.warpPerspective(
                    raw, window(x - R, y - R) @ matrices[f], (SIDE, SIDE)
                )
        results = []
        for z in t.itertuples():
            at = observed[z.source_frame]
            near = at[at.track_id.ne(z.track_id)]
            clearance = np.hypot(near.x - z.cx, near.y - z.cy).min()
            err = np.nan
            if z.sample == "hidden":
                gt = at[at.track_id.eq(z.track_id)].iloc[0]
                err = np.hypot(gt.x - z.cx, gt.y - z.cy)
            a, p, b = [views[z.Index, i] for i in range(3)]
            radius = 12 if z.vehicle == "motorcycle" else 20
            left, u = witness(a, p, radius)
            right, v = witness(b, p, radius)
            results.append(
                dict(
                    row=z.Index,
                    left=left,
                    right=right,
                    clearance=clearance,
                    err=err,
                    verified=u and v and clearance > limit * 2,
                )
            )
        scores = pd.DataFrame(results).set_index("row")
        d = d.join(t[["cx", "cy"]]).join(scores)
        d["verified"] = d.verified.eq(True)
        for _, g in d[d.trial.eq("actual") & d["sample"].eq("gap")].groupby(
            "source_frame"
        ):
            # Do not use an optical estimate next to another proposed recovery.
            xy = g[["cx", "cy"]].to_numpy()
            alt = g[["x", "y"]].to_numpy()
            candidates = np.where(g["pass"].to_numpy()[:, None], alt, xy)
            distance = np.linalg.norm(xy[:, None] - candidates[None, :], axis=2)
            np.fill_diagonal(distance, np.inf)
            d.loc[g.index[(distance <= 2 * limit).any(axis=1)], "verified"] = False
        d.to_csv(trial / f"{folder.name}{suffix}.csv", index=False)
        print(folder.name, d.groupby(["sample", "trial"]).verified.agg(["sum", "size"]))
        print(d[d.verified].groupby(["sample", "trial"]).err.agg(["median", "max"]))
        print(
            d[d.verified & ~d["pass"] & d["sample"].eq("gap")][
                [
                    "clip",
                    "track_id",
                    "source_frame",
                    "cx",
                    "cy",
                    "left",
                    "right",
                    "delta",
                ]
            ]
            .round(2)
            .to_string(index=False)
        )

    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    for folder in [out / "gaps", out / "bridge"]:
        if not (trial / f"{folder.name}.csv").exists():
            inspect(folder)
        # The prior junction trial defaults to 8 px/16 px separation;
        # keep that result. Also run the protocol's 12 px/24 px separation.
        for kind in ["cache", "retile"]:
            if not (folder / f"{kind}-12-decisions.csv").exists():
                score(pd.read_csv(folder / "cases.csv"), kind == "retile", folder, 12)
        if not (trial / f"{folder.name}-12.csv").exists():
            inspect(folder, 12)


def run_continuity_packs():
    """Find traffic-backed controls when the fixed midpoints have no such neighbours."""
    from continuity_match import neighbours_trial as trial, order_witnesses, neighbours_check as check
    from continuity_match import side, compatible, gallery, patches
    from continuity_match import spaced
    from continuity_base import clips, pd, np, cv2, out
    from continuity_base import control
    from continuity_base import read
    from continuity_base import PPM, exclusive

    def find(t, exclude):
        groups = dict(tuple(t.groupby("track_id")))
        at = {
            f: (g.track_id.values, g[["x", "y"]].values, g.piece.values)
            for f, g in t.groupby("source_frame")
        }

        def nearby(tags, xy, p):
            d = np.linalg.norm(xy - p, axis=1)
            return tags[d.argsort()]

        for _, g in t.groupby("piece"):
            tag = g.track_id.iat[0]
            if tag in exclude or len(g) < 21:
                continue
            frames = g.source_frame.to_numpy()
            xy = g[["x", "y"]].values
            for n in [6, 9, 12, 15, 16]:
                for i in range(7, len(g) - n - 7):
                    j = i + n + 1
                    if np.linalg.norm(xy[j] - xy[i]) < 2 * PPM:
                        continue
                    end, start = frames[i], frames[j]
                    times = [at[end], at[start]]
                    # Need neighbours on both sides before doing the full test;
                    # a discarded rival must never expose the hidden position.
                    if None in order_witnesses(times, xy[i], xy[j], [tag]):
                        continue
                    before = np.r_[i - 7 : i - 1, i]
                    p = side(tag, frames[before], xy[before], True)
                    q = side(tag, frames[j : j + 7], xy[j : j + 7], False)
                    if p is None or q is None or compatible(p, q) is None:
                        continue
                    clear = True
                    for k in range(i + 1, j):
                        ids, pts, _ = at[frames[k]]
                        pos = xy[i] + (xy[j] - xy[i]) * ((k - i) / (j - i))
                        if np.any(
                            np.linalg.norm(pts[ids != tag] - pos, axis=1) <= 1.5 * PPM
                        ):
                            clear = False
                            break
                    if not clear:
                        continue
                    ids, pts, _ = at[start]
                    for other in nearby(ids, pts, xy[j]):
                        if other == tag:
                            continue
                        alt = spaced(groups, other, start, False, True)
                        if len(alt) >= 3:
                            break
                    else:
                        continue
                    if None in order_witnesses(times, xy[i], xy[j], [tag, other]):
                        continue
                    left = spaced(groups, tag, end, True, True)
                    right = spaced(groups, tag, start, False, True)
                    event = dict(a=tag, end=end, start=start)
                    yield dict(event, b=tag, kind="same"), left, right
                    yield dict(event, b=other, kind="nearest"), left, alt
                    break

    def run():
        cv2.setNumThreads(2)
        nat = pd.read_csv(out / "centres" / "natural.csv")
        rows = []
        for c in clips():
            avoid = nat[nat["clip"] == c.name]
            t = read(c) if len(avoid) else control(c, "boxes")
            t = t[t.class_name.ne("motorcycle")]
            todo = list(find(t, set(avoid.a) | set(avoid.b)))
            print(c.name, len(todo) // 2, "bracketed controls", flush=True)
            if not todo:
                continue
            sample = patches(c, t, todo)
            records = []
            for z, left, right in todo:
                a, b = [sample[k] for k in left], [sample[k] for k in right]
                votes, score = gallery(a, b, 12)
                records.append(
                    dict(
                        z, clip=c.name, votes=votes, wide=gallery(a, b)[0], score=score
                    )
                )
            del sample
            q = pd.DataFrame(records)
            rows.extend(check(c, "natural" if len(avoid) else "test", q))
        if not rows:
            print("No controls. Not released.")
            return
        tests = pd.DataFrame(rows)
        tests.to_csv(trial / "pack-check.csv", index=False)
        print(
            tests.groupby(["clip", "kind"]).agg(
                n=("a", "size"),
                ids=("a", "nunique"),
                visual=("visual", "sum"),
                pass_all=("corroborated", "sum"),
            )
        )
        print(
            tests[tests.corroborated].groupby(["clip", "kind"]).a.unique().to_string()
        )
        prior = pd.read_csv(trial / "tests.csv")
        all_tests = pd.concat([prior, tests], ignore_index=True)
        if (
            all_tests.loc[all_tests.kind.isin(["rival", "swap"]), "corroborated"].any()
            or not tests.loc[tests.kind.eq("same"), "corroborated"].any()
        ):
            print("Insufficient support, not released.")
            return
        keys = ["clip", "a", "b", "end", "start"]
        links = prior[prior.kind.eq("natural")].merge(
            nat[keys + ["clear"]], on=keys, validate="one_to_one"
        )
        links["selected"] = False
        for _, g in links[links.clear & links.corroborated].groupby("clip"):
            links.loc[exclusive(g).index, "selected"] = True
        links.to_csv(trial / "supplement.csv", index=False)

    run()


def run_continuity_stories():
    """Six short case studies: queue restarts, a sign, and the remaining unresolved end."""
    import sys
    from continuity_base import pd, np, cv2, out, clips, stride, images, save, window, primary
    from continuity_render import camera, ring, trails, segmented, SOFT
    from continuity_evidence import reviewed_trial as prior
    from continuity_evidence import traffic_trial as final
    from east_routes import movie, clock, pixels, titles, text, DARK, GOLD, MINT, LILAC, BG, INK, LIGHT, FPS

    W, H = 1504, 846
    HEADS = {
        "traffic order": "Reappearing between the same two cars",
        "stopped restart": "Restart after a stop",
        "tail": "Stationary at the end of the clip",
        "unresolved": "No confirmed return",
    }
    DESCRIPTIONS = {
        "traffic order": "The preceding and following cars stay in order.",
        "stopped restart": "The vehicle is visible moving on both sides of the stop.",
        "tail": "Saved detections agree while the vehicle is stopped.",
        "unresolved": "An obstruction hides part of the vehicle.",
    }

    def episodes(root):
        c = next(clips("main"))
        after = pd.read_csv(root / f"input-{primary}.csv", low_memory=False)
        before = pd.read_csv(prior / f"input-{primary}.csv", low_memory=False)
        joins = pd.read_csv(final / "links.csv")
        stops = pd.read_csv(out / "departure/decisions.csv")
        entries = pd.read_csv(root / "entries.csv")
        actions = [
            tuple(z)
            for z in joins[joins["clip"].eq(c.name)][
                ["a", "b", "end", "start", "reason"]
            ].values
        ]
        actions.extend(
            (z.a, z.a, z.end, z.start, "tail")
            for z in stops[
                stops.kind.eq("tail") & stops.selected & stops["clip"].eq(c.name)
            ].itertuples()
        )
        actions.extend(
            (z.track_id, z.track_id, z.last, c.frames[-1], "unresolved")
            for z in entries[entries.outcome.str.startswith("ends")].itertuples()
        )
        result = []
        offset = 0
        for i, (a, b, end, start, reason) in enumerate(actions, 1):
            seq = after[after.track_id == a]
            if not len(seq) or (a != b and after.track_id.eq(b).any()):
                raise ValueError("Wrong release for the requested links")
            lo = max(end - stride * 14, seq.source_frame.min())
            hi = min(c.frames[-1], start + stride * 14)
            frames = list(range(lo, hi + 1, stride))
            group = before[before.track_id.isin([a, b])]
            keep = segmented(seq[seq.source_frame.between(lo, hi)])
            was = segmented(group[group.source_frame.between(lo, hi)])
            if (
                keep.source_frame.duplicated().any()
                or was.source_frame.duplicated().any()
            ):
                raise ValueError("Multiple positions at one time")
            chapter = dict(
                number=i,
                start_s=offset * stride / FPS,
                offset=offset,
                samples=len(frames),
                first=lo,
                last=hi,
                earlier=a,
                later=b,
                end=end,
                start=start,
                reason=reason,
                offered=len(keep),
                before=len(was),
            )
            result.append((chapter, frames, was, keep, camera(keep, frames)))
            offset += len(frames)
        return c, result

    def draw(scene, i, raw, mat, count):
        z, frames, was, keep, centres = scene
        f = frames[i]
        a, b, why = z["earlier"], z["later"], z["reason"]
        label = HEADS[why]
        color = MINT if why != "unresolved" else GOLD
        board = np.full((H, W, 3), BG, np.uint8)
        tags = [
            text(
                23,
                31,
                f"{z['number']:02d} / {count:02d}       {label}",
                28,
                INK,
                bold=True,
            ),
            text(
                W - 24,
                31,
                f"Baner Road      /      {clock(f)}      /      Frame {f}",
                22,
                LIGHT,
                "rm",
            ),
        ]
        overview = board[65:257]
        over = window(0, -8, 0.725)
        overview[:] = cv2.warpPerspective(
            raw, over @ mat, (W, len(overview)), borderValue=BG
        )
        cx, cy = centres.loc[f]
        scale = 2.7
        crop = window(cx - 404 / scale, cy - 192 / scale, scale)
        corners = pixels(over @ np.linalg.inv(crop), [[0, 0], [807, 383]])
        for shade, size in [(DARK, 5), (INK, 2)]:
            cv2.rectangle(
                overview, tuple(corners[0]), tuple(corners[1]), shade, size, 16
            )
        pic = board[283:667, :808]
        original = cv2.warpPerspective(
            raw, crop @ mat, (808, 384), flags=cv2.INTER_CUBIC, borderValue=BG
        )
        pic[:] = original
        current = keep[keep.source_frame.eq(f)]
        label, detail = "No position", "The map leaves this sample blank."
        tone = LIGHT
        if len(current):
            r = current.iloc[0]
            tone = color
            trails(pic, crop, keep, f, {a: color}, 11)
            mark = pixels(crop, [[r.x, r.y]])[0]
            radius = 44 if r.class_name == "motorcycle" else 73
            if not all(radius <= u < l - radius for u, l in zip(mark, (808, 384))):
                raise ValueError("Subject out of the crop")
            mask = np.zeros(pic.shape[:2], np.uint8)
            cv2.circle(mask, tuple(mark), radius, 255, -1)
            cv2.copyTo(original, mask, pic)
            ring(pic, mark, radius, tone)
            label = f"Track #{a}"
            detail = (
                "Tracker observation"
                if r.source == "tracker"
                else "Repeated detector evidence"
                if r.stage == "series"
                else "Two views confirm this position"
                if r.stage == "views"
                else "Detector and motion agree"
            )
        old = f"#{a}    /    #{b}" if a != b else f"#{a}"
        summary = f"{len(keep)} of {len(frames)} positions in this shot"
        tags.extend(
            [
                text(848, 311, "Before this pass", 21, LIGHT),
                text(848, 359, old, 30, GOLD, bold=True),
                text(848, 437, label, 33, tone, bold=True),
                text(848, 485, detail, 23, INK),
                text(848, 585, DESCRIPTIONS[why], 21, LIGHT),
                text(848, 634, summary, 23, INK, bold=True),
            ]
        )
        # A coloured bar means a point exists at that exact time, regardless
        # of identity. Two fragments which have been linked still show a gap.
        x, w = 214, W - 214 - 26
        for series, y, caption in [
            (was, 727, "Previous IDs"),
            (keep, 793, "Current ID"),
        ]:
            tags.append(text(25, y, caption, 23, INK, bold=True))
            board[y - 9 : y + 9, x : x + w] = SOFT
            for p in series.itertuples():
                idx = (p.source_frame - frames[0]) // stride
                shade = color if series is keep else GOLD if p.track_id == a else LILAC
                start, stop = np.rint(
                    x + w * np.array([idx, idx + 1]) / len(frames)
                ).astype(int)
                board[y - 9 : y + 9, start:stop] = shade
        px = round(x + w * (i + 0.5) / len(frames))
        cv2.line(board, (px, 697), (px, 819), DARK, 6)
        cv2.line(board, (px, 697), (px, 819), INK, 2)
        titles(board, tags)
        return board

    def run(root, preview):
        c, scenes = episodes(root)
        job = None if preview else movie(root / "stops.mp4", W, H, stride)
        try:
            for scene in scenes:
                z, frames = scene[:2]
                for f, img in images([z["start"]] if preview else frames):
                    board = draw(scene, frames.index(f), img, c.matrix(f), len(scenes))
                    if preview:
                        save(root / f"stop-{z['earlier']}.jpg", board)
                    else:
                        job.stdin.write(board.tobytes())
                print(z["number"], z["reason"], z["earlier"], z["later"], flush=True)
        finally:
            if job:
                job.stdin.close()
                if job.wait():
                    raise RuntimeError("Video encoding failed")
        if not preview:
            pd.DataFrame([s[0] for s in scenes]).to_csv(root / "stops.csv", index=False)

    cv2.setNumThreads(2)
    run(out / sys.argv[1], "--preview" in sys.argv)


def run_continuity_votes():
    """Compare one orientation with corroboration. No use of manual landmarks in selection."""
    from continuity_evidence import table, views_trial as trial, clips, pd, np
    from continuity_base import stride

    def within(g, small):
        if small:
            return g[g.name == "motorcycle"]
        return g[g.name.isin(["car", "bus", "truck", "van", "tricycle"])]

    def choose(p, group, at, single=False):
        if min(p.na, p.nb) < 4:
            return "insufficient features", {}
        if np.hypot(p.ax - p.bx, p.ay - p.by) > 12:
            return "disagree", {}
        opts = within(group, p.vehicle == "motorcycle")
        if single:
            opts = opts[opts.view == 0]
        opts = opts[
            (np.hypot(opts.x - p.ax, opts.y - p.ay) <= 12)
            & (np.hypot(opts.x - p.bx, opts.y - p.by) <= 12)
        ]
        strong = opts[opts.score.ge(0.35)]
        if not len(strong):
            return "no strong detection", {}
        anchor = strong.loc[strong.score.idxmax()]
        dist = np.hypot(opts.x - anchor.x, opts.y - anchor.y)
        near = opts[(dist <= 6) & opts.score.ge(0.2)]
        data = dict(
            x=anchor.x,
            y=anchor.y,
            view=int(anchor["view"]),
            box=int(anchor.box),
            name=anchor["name"],
            score=anchor.score,
            votes=near.view.nunique(),
        )
        if not single and data["votes"] < 2:
            return "single view", data
        if (dist[opts.score.ge(0.35)] > 6).any():
            return "conflicting detections", data
        others = at[at.track_id != p.track_id]
        data["clearance"] = np.hypot(others.x - anchor.x, others.y - anchor.y).min()
        if not data["clearance"] > 24:
            return "conflict", data
        if p.sample == "hidden":
            real = at[at.track_id == p.track_id].iloc[0]
            data["error"] = np.hypot(real.x - anchor.x, real.y - anchor.y)
        return "supported", data

    def score():
        v = pd.read_csv(trial / "detections.csv")
        crops = dict(tuple(v.groupby(["case", "source_frame"])))
        t = pd.read_csv(trial / "cases.csv")
        motions = pd.read_csv(trial / "carry.csv").merge(
            t, on=["case", "trial"], validate="many_to_one"
        )
        if len(motions) != t.missing.sum():
            raise ValueError("Incomplete optical tests")
        frames = {f: g for c in clips() for f, g in table(c).groupby("source_frame")}
        rows = []
        for single in [True, False]:
            for p in motions.itertuples():
                g = crops.get((p.case, p.source_frame), v.iloc[:0])
                reason, values = choose(p, g, frames[p.source_frame], single)
                rows.append(
                    dict(
                        mode="one" if single else "vote",
                        case=p.case,
                        clip=p.clip,
                        trial=p.trial,
                        sample=p.sample,
                        track_id=p.track_id,
                        source_frame=p.source_frame,
                        reason=reason,
                        **values,
                    )
                )
        decisions = pd.DataFrame(rows)
        active = decisions[
            (decisions["sample"] == "gap")
            & (decisions.trial == "actual")
            & (decisions.reason == "supported")
        ]
        for _, p in active.groupby(["mode", "source_frame"]):
            xy = p[["x", "y"]].values
            conflict = (np.linalg.norm(xy[:, None] - xy[None, :], axis=2) <= 24).sum(
                axis=1
            ) > 1
            decisions.loc[p.index[conflict], "reason"] = "collision"
        decisions["accepted"] = decisions.reason == "supported"
        summary = decisions.groupby(["mode", "sample", "trial"]).agg(
            samples=("case", "size"),
            added=("accepted", "sum"),
            max_px=("error", "max"),
            median_px=("error", "median"),
        )
        print(summary.round(2))
        print(
            pd.crosstab(
                decisions[
                    decisions["sample"].eq("gap") & decisions.trial.eq("actual")
                ].reason,
                decisions["mode"],
            )
        )
        voted = decisions[decisions["mode"] == "vote"]
        print(
            voted[voted.accepted & voted["sample"].eq("gap")]
            .groupby("track_id")
            .source_frame.agg(["size", "min", "max"])
        )
        decisions.to_csv(trial / "decisions.csv", index=False)
        # No estimate after a termination. Just record support near the last
        # observed centre so that the operator can review visibility by frame.
        screen = []
        for z in pd.read_csv(trial / "tails.csv").itertuples():
            for f in range(z.first + stride, z.last, stride):
                g = within(
                    crops.get((z.case, f), v.iloc[:0]), z.vehicle == "motorcycle"
                )
                g = g[np.hypot(g.x - z.x0, g.y - z.y0) <= 16]
                n = 0
                if len(g):
                    peak = g.loc[g.score.idxmax()]
                    n = g[np.hypot(g.x - peak.x, g.y - peak.y) <= 6].view.nunique()
                screen.append(
                    dict(
                        case=z.case,
                        source_frame=f,
                        track_id=z.track_id,
                        views=n,
                        score=g.score.max(),
                        strong=n >= 2 and g.score.max() >= 0.35,
                    )
                )
        screen = pd.DataFrame(screen)
        print("Terminal screen:", len(screen), int(screen.strong.sum()))
        screen.to_csv(trial / "visibility.csv", index=False)

    score()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "continuity_bridge": run_continuity_bridge,
        "continuity_optical": run_continuity_optical,
        "continuity_packs": run_continuity_packs,
        "continuity_stories": run_continuity_stories,
        "continuity_votes": run_continuity_votes,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
