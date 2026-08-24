"""Continuity trials: run one study per process; see README for inputs."""


def run_continuity_arrival():
    """Anchor a stationary chain in evidence of a recent arrival, not static clutter."""
    from continuity_match import stop_trial as first
    from continuity_base import out, clips, pd, np, stride, primary
    from continuity_base import PPM, exclusive
    from continuity_match import relabel
    from continuity_base import qualified, movements, check, report, control

    trial = out / "arrival"

    def arrived(xy, times, end):
        recent = (times <= end) & (times >= end - 10 * stride)
        p = xy[recent]
        if len(p) < 10:
            return False
        return np.linalg.norm(p[-1] - p[0]) >= 2 * PPM

    def assess(t, p):
        riders = t[t.class_name.eq("motorcycle")]
        paths = {
            k: (g[["x", "y"]].values, g.source_frame.values)
            for k, g in riders.groupby("track_id")
        }
        at = {
            f: (g.track_id.values, g[["x", "y"]].values)
            for f, g in riders.groupby("source_frame")
        }

        def clear(z):
            for f, x, y in [(z.end, z.x0, z.y0), (z.start, z.x1, z.y1)]:
                ids, xy = at[f]
                # Hide both unused parts of a synthetic swap: neither endpoint
                # can exploit simultaneous visibility of the two ID numbers.
                other = xy[(ids != z.a) & (ids != z.b)]
                if np.any(np.linalg.norm(other - [x, y], axis=1) <= PPM):
                    return False
            return True

        p = p.copy()
        p["arrival"] = [arrived(*paths[z.a], z.end) for z in p.itertuples()]
        p["clear"] = [clear(z) for z in p.itertuples()]
        p["proposed"] = p.status.eq("supported") & p.clear
        p["accepted"] = False
        if not len(p):
            return p
        if not p.kind.eq("natural").all():
            p["accepted"] = p.proposed & p.arrival
            return p
        unique = exclusive(p[p.proposed])
        active = set()
        for i, row in unique.sort_values("end").iterrows():
            if row.arrival or row.a in active:
                p.loc[i, "accepted"] = True
                active.add(row.b)
        return p

    def run():
        trial.mkdir(exist_ok=True)
        raw = pd.read_csv(first / "links.csv")
        decisions = []
        for c in clips():
            v = raw[raw["clip"] == c.name]
            parent = pd.read_csv(out / "spaced" / f"input-{c.name}.csv")
            decisions.append(assess(parent, v[v.kind.eq("natural")]))
            if c.name != primary:
                decisions.append(assess(control(c, "boxes"), v[~v.kind.eq("natural")]))
        data = pd.concat(decisions)
        data.to_csv(trial / "decisions.csv", index=False)
        print(
            data.groupby("kind").agg(
                close=("arrival", "size"),
                moving=("arrival", "sum"),
                visual=("proposed", "sum"),
                final=("accepted", "sum"),
            )
        )
        print(
            data[data.kind.ne("same") & data.accepted][
                ["clip", "a", "b", "end", "start", "gap", "kind", "arrival"]
            ]
        )
        if (data.kind.eq("other") & data.accepted).any():
            raise ValueError("Swapped succession succeeded")
        before, after, labels = [], [], []
        for c in clips():
            q = pd.read_csv(out / "spaced" / f"input-{c.name}.csv")
            v = relabel(
                q,
                data[data["clip"].eq(c.name) & data.kind.eq("natural") & data.accepted],
            )
            v.to_csv(trial / f"input-{c.name}.csv", index=False)
            before.extend(qualified(c, q))
            after.extend(qualified(c, v))
            labels.extend(check(c, v, "arrival"))
        report(labels, trial)
        movements(before, after, trial)

    run()


def run_continuity_centres():
    """Challenge small-foreground matching with the nearest real alternative body."""
    from continuity_match import spaced_trial as prior, read, control, pd, np, cv2, gallery, clips, spaced
    from continuity_match import patches, exclusive, analyze

    trial = prior.parent / "centres"

    def dates(z, side):
        return [
            (z.a if side == "left" else z.b, int(f)) for f in getattr(z, side).split()
        ]

    def match(c, split, q):
        t = control(c, "boxes") if split else read(c)
        t = t[~t.class_name.eq("motorcycle")]
        groups = dict(tuple(t.groupby("track_id")))
        by_time = dict(tuple(t.groupby("source_frame")))
        tasks = []
        for z in q.itertuples():
            left, right = dates(z, "left"), dates(z, "right")
            tasks.append((z, left, right))
            at = by_time[z.start]
            true = at[at.track_id.eq(z.b)].iloc[0]
            opts = at[~at.track_id.isin([z.a, z.b])]
            dist = np.hypot(opts.x - true.x, opts.y - true.y)
            for tag in opts.loc[dist.sort_values().index].track_id:
                alt = spaced(groups, tag, z.start, False, split)
                if len(alt) >= 3:
                    tasks.append((z._replace(kind="nearest", b=tag), left, alt))
                    break
        samples = patches(c, t, tasks)
        data = []
        for z, a, b in tasks:
            x, y = [samples[k] for k in a], [samples[k] for k in b]
            votes, score = gallery(x, y, 12)
            wide = z.spaced if z.kind != "nearest" else gallery(x, y)[0]
            data.append(
                dict(
                    clip=c.name,
                    a=z.a,
                    b=z.b,
                    kind=z.kind,
                    end=z.end,
                    start=z.start,
                    votes=votes,
                    score=score,
                    wide=wide,
                )
            )
        return pd.DataFrame(data)

    def records(kind):
        q = pd.read_csv(prior / f"{kind}.csv")
        groups = []
        for name, g in q.groupby("clip"):
            target = trial / f"windows-{kind}-{name}.csv"
            if not target.exists():
                p = match(next(clips(int(name))), kind == "test", g)
                p.to_csv(target, index=False)
            else:
                p = pd.read_csv(target)
            print(
                kind,
                name,
                p.groupby("kind")
                .votes.agg(["size", lambda k: (k >= 3).sum()])
                .to_numpy()
                .tolist(),
                flush=True,
            )
            groups.append(p)
        counts = pd.concat(groups)
        counts.to_csv(trial / f"windows-{kind}.csv", index=False)
        actual = q.merge(
            counts[counts.kind.ne("nearest")],
            on=["clip", "a", "b", "kind", "end", "start"],
            validate="one_to_one",
        )
        nearest = counts[counts.kind.eq("nearest")]
        print(
            "Nearest vs original / compact",
            len(nearest),
            nearest.wide.ge(3).sum(),
            nearest.votes.ge(3).sum(),
        )
        print(
            actual[actual.kind.ne("same")][
                ["kind", "a", "b", "hits", "spaced", "votes", "score"]
            ].round(2)
        )
        actual["eligible"] |= actual.clear & actual.votes.ge(3)
        actual["selected"] = False
        if kind == "natural":
            for _, p in actual[actual.eligible].groupby("clip"):
                actual.loc[exclusive(p).index, "selected"] = True
        actual.to_csv(trial / f"{kind}.csv", index=False)
        return not nearest.votes.ge(3).any()

    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    a, b = records("natural"), records("test")
    if a and b:
        analyze(trial)
    else:
        print("Do not adopt the compact gallery alone: nearest vehicle false matches")


def run_continuity_challenge():
    """New time splits and all motion-feasible alternatives, not just nearest."""
    import sys

    from continuity_match import patches, evidence
    from continuity_base import links_Path as Path, test, PPM
    from continuity_base import control
    from continuity_match import MAX_MISSING, order_trial as order
    from continuity_base import pd, np, clips, out, stride, cv2

    trial = out / "challenge"

    def trials(t):
        by_time = {}
        pieces = []
        for _, g in t.sort_values(["track_id", "source_frame"]).groupby("piece"):
            if len(g) < 5:
                continue
            if (
                g.track_id.nunique() != 1
                or not g.source_frame.diff().dropna().eq(stride).all()
            ):
                raise ValueError("Non-contiguous piece")
            tag, small = (
                int(g.track_id.iloc[0]),
                bool(g.class_name.eq("motorcycle").all()),
            )
            f, xy = g.source_frame.to_numpy(), g[["x", "y"]].to_numpy()
            pieces.append((tag, small, f, xy))
            for j in range(len(g) - 4):
                b = Path(tag, small, f[j : j + 5], xy[j : j + 5])
                by_time.setdefault((f[j], small), []).append((b, b.velocity(True)))
        for tag, small, times, xy in pieces:
            for gap in range(MAX_MISSING + 1):
                n = len(xy) - gap
                if n < 10:
                    continue
                for i in sorted({round(n / 3), round(2 * n / 3)} - {n // 2}):
                    if i < 5 or i > n - 5:
                        continue
                    a = Path(tag, small, times[i - 5 : i], xy[i - 5 : i])
                    t = times[i + gap]
                    u = a.velocity(False)
                    targets = by_time[t, small]
                    # A necessary upper bound from continuity_links.test, so the
                    # prefilter cannot discard an eligible wrong successor.
                    predicted = a.xy[-1] + u * (gap + 1)
                    offsets = np.array([b.xy[0] for b, v in targets]) - predicted
                    possible = (
                        np.linalg.norm(offsets, axis=1)
                        <= PPM * (1.05 + 0.25 * gap) + 1e-6
                    )
                    hits = []
                    for j in np.flatnonzero(possible):
                        b, v = targets[j]
                        if test(a, b, u, v) is not None:
                            hits.append(b.tag)
                    yield dict(
                        a=tag,
                        small=small,
                        end=a.end,
                        start=t,
                        gap=gap,
                        same=tag in hits,
                        alternatives=len(targets) - 1,
                        rivals=" ".join(str(k) for k in hits if k != tag),
                    )

    def generate():
        trials_table = pd.DataFrame(
            [
                dict(clip=c.name, **row)
                for c in clips("other")
                for row in trials(control(c, "boxes"))
            ]
        )
        keys = ["clip", "a", "end", "start"]
        m = pd.read_csv(order / "controls.csv")
        if trials_table.duplicated(keys).any() or len(trials_table.merge(m, on=keys)):
            raise ValueError("Repeated control")
        trials_table.to_csv(trial / "splits.csv", index=False)
        trials_table["wrong"] = trials_table.rivals.str.split().str.len()
        print(
            trials_table.groupby("gap").agg(
                n=("same", "size"),
                same=("same", "sum"),
                alternatives=("alternatives", "sum"),
                wrong=("wrong", "sum"),
            )
        )

    def examine():
        cv2.setNumThreads(2)
        rows = pd.read_csv(trial / "splits.csv", keep_default_na=False)
        results = []
        for clip in clips("other"):
            target = trial / f"pixels-{clip.name}.csv"
            if target.exists():
                results.append(pd.read_csv(target))
                continue
            todo, meta = [], []
            for z in rows[rows["clip"].eq(clip.name)].itertuples():
                for b in ([z.a] if z.same else []) + [int(k) for k in z.rivals.split()]:
                    left = [
                        (z.a, f) for f in range(z.end - 2 * stride, z.end + 1, stride)
                    ]
                    right = [
                        (b, f) for f in range(z.start, z.start + 3 * stride, stride)
                    ]
                    meta.append(
                        dict(
                            clip=clip.name,
                            a=z.a,
                            b=b,
                            kind="same" if b == z.a else "swap",
                            gap=z.gap,
                            small=z.small,
                            end=z.end,
                            start=z.start,
                        )
                    )
                    todo.append((z, left, right))
            src = control(clip, "boxes")
            samples = patches(clip, src, todo)
            print("Extra windows", clip.name, len(todo), len(samples), flush=True)
            for record, (z, left, right) in zip(meta, todo, strict=True):
                record.update(
                    evidence(
                        [samples[k] for k in left], [samples[k] for k in right], z.small
                    )
                )
            del samples
            q = pd.DataFrame(meta)
            q.to_csv(target, index=False)
            results.append(q)
        t = pd.concat(results)
        t.to_csv(trial / "matches.csv", index=False)
        print(t.groupby("kind").distinct.agg(["size", "sum"]))
        print(
            t[t.kind.eq("swap")]
            .sort_values("strong", ascending=False)
            .head(16)
            .round(2)
            .to_string(index=False)
        )

    trial.mkdir(exist_ok=True)
    if not (trial / "splits.csv").exists():
        generate()
    if "pixels" in sys.argv:
        examine()


def run_continuity_guard():
    """Hold the graph fixed and veto weak joins. Short links are not pixel proof."""
    import sys
    from continuity_match import ordered, assess, order_trial as order
    from continuity_match import pixels_trial as pixels
    from continuity_base import out, pd, np
    from continuity_base import PPM
    from continuity_base import control

    def guard(scores, strict=False):
        if strict:
            return scores.distinct
        return scores.distinct | (scores.gap.le(5) & scores.strong.ge(0.60))

    def select(clip, q, strict):
        metrics = pd.read_csv(pixels / f"matches-{clip.name}.csv")
        v = metrics[metrics.kind.eq("natural")].set_index("ref").loc[q.index]
        if not (
            q.a.eq(v.a) & q.b.eq(v.b) & q.end.eq(v.end) & q.start.eq(v.start)
        ).all():
            raise ValueError("Pixel measures do not correspond to the motion graph")
        s = control(clip, "boxes").groupby("track_id")[["x", "y"]]
        disp = s.max() - s.min()
        spans = np.hypot(disp.x, disp.y)
        q["span"] = np.maximum(q.a.map(spans), q.b.map(spans))
        for col in ["votes", "strong", "median", "distinct", "gap"]:
            q[col] = v[col]
        q["ordered"] = q.index.isin(ordered(q).index)
        q["support"] = np.where(
            q.distinct,
            "two-way",
            np.where(guard(q), "motion, not vetoed", "weak or too long"),
        )
        return q[q.ordered & q.span.ge(2 * PPM) & guard(q, strict)]

    def evaluate(mode):
        directory = out / mode
        if (directory / "links.csv").exists():
            raise FileExistsError(directory)
        assess(lambda c, q: select(c, q, mode == "strict"), directory, mode)
        a = pd.read_csv(directory / "links.csv")
        print(a[a.accepted].groupby(["clip", "support"]).size())

    def challenge():
        m = pd.read_csv(order / "controls.csv")
        src = pd.read_csv(pixels / "matches.csv")
        s = src[~src.kind.eq("natural") & src.gap.le(8)].copy()
        a = pd.read_csv(out / "challenge" / "splits.csv")
        p = pd.read_csv(out / "challenge" / "matches.csv")
        entries = []
        for name, v, n, nr in [
            ("middle", s, m.kind.eq("same").sum(), m.kind.eq("swap").sum()),
            ("shift", p, len(a), a.alternatives.sum()),
        ]:
            v["strict"] = guard(v, True)
            v["guarded"] = guard(v)
            for kind, amount in [("same", n), ("swap", nr)]:
                q = v[v.kind.eq(kind)]
                entries.append(
                    dict(
                        location=name,
                        kind=kind,
                        compared=amount,
                        motion=len(q),
                        strict=q.strict.sum(),
                        guarded=q.guarded.sum(),
                    )
                )
        report = pd.DataFrame(entries)
        report.to_csv(out / "challenge" / "decisions.csv", index=False)
        print(report.to_string(index=False))
        print(p[p.kind.eq("swap") & p.guarded].round(2).to_string(index=False))

    for mode in sys.argv[1:]:
        if mode in ("strict", "guarded"):
            evaluate(mode)
        elif mode == "challenge":
            challenge()
        else:
            raise ValueError(mode)


def run_continuity_supplement():
    """Separate non-rider, non-overlapping movement proposals. No new official IDs."""
    from continuity_base import clips, out, pd, np, cv2, stride
    from continuity_base import report, check
    from continuity_base import read
    from approach_routes import supplemental, TOL
    from approach_rules import candidates, moving_bodies
    from approach_views import transform

    trial = out / "additional"

    def run(c):
        raw = {f: c.boxes(f) for f in c.frames}
        inputs = {f: candidates(b) for f, b in raw.items()}
        motion = moving_bodies(inputs, c.mats)
        initial = read(c)
        add = supplemental(initial, stride, motion)
        if not len(add):
            return pd.DataFrame(columns="track_id source_frame x y class_name".split())
        origin, clearance = {}, {}
        for f, g in add.groupby("source_frame"):
            a = raw[f]
            pts = transform(c.matrix(f), (a[:, :2] + a[:, 2:4]) / 2)
            prior = initial.loc[initial.source_frame.eq(f), ["x", "y"]].to_numpy()
            for z in g.itertuples():
                ds = np.linalg.norm(pts - [z.x, z.y], axis=1)
                j = np.flatnonzero((ds < 0.01) & np.isclose(a[:, 4], z.confidence))
                if not len(j):
                    raise ValueError("Non-detector supplement")
                origin[z.Index] = [int(j[0]), int(a[j[0], 5])]
                clearance[z.Index] = np.linalg.norm(prior - [z.x, z.y], axis=1).min()
        add[["box_index", "box_class"]] = pd.DataFrame.from_dict(origin, orient="index")
        add["clearance"] = pd.Series(clearance)
        if (
            add.clearance.min() <= 2 * TOL
            or add.duplicated(["source_frame", "box_index"]).any()
        ):
            raise ValueError("Attributed to another ID")
        cols = "track_id source_frame class_name x y link confidence box_index box_class clearance".split()
        return add[cols]

    trial.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    labels = []
    for c in clips():
        f = trial / f"proposals-{c.name}.csv"
        if f.exists():
            extra = pd.read_csv(f)
        else:
            extra = run(c)
            extra.to_csv(f, index=False)
        m = read(c)
        full = pd.concat([m, extra], ignore_index=True) if len(extra) else m
        labels.extend(check(c, full, "supplement"))
        print(c.name, len(extra), extra.track_id.nunique(), flush=True)
    report(labels, trial)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "continuity_arrival": run_continuity_arrival,
        "continuity_centres": run_continuity_centres,
        "continuity_challenge": run_continuity_challenge,
        "continuity_guard": run_continuity_guard,
        "continuity_supplement": run_continuity_supplement,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
