"""East runs: run one study per process; see README for inputs."""


def run_east_entry_check():
    """Cross-check visual left-line passages against the frozen entry list. Read-only inputs."""
    import sys

    from playback_review import src, matrices, np, pd, cv2, stride, FPS
    from continuity_base import clips, images
    from east_routes import section, INBOUND
    from east_routes import BG, DARK, GOLD, MINT, INK, LIGHT, titles, text, movie, window, clock
    from playback_review import sub, fade, ink, composite, SHIFT

    out = src.parent / "entry-audit"
    gate = section(INBOUND).iloc[0]
    W, H = 1200, 502

    def check():
        steps = next(clips("main")).frames
        marks = pd.read_csv(out / "visual-crossings.csv")
        data = pd.read_csv(src / "map" / "positions.csv", low_memory=False)
        entries = pd.read_csv(src / "entries.csv").set_index("track_id")
        if marks.matched_track_id.duplicated().any() or set(entries.index) - set(
            marks.matched_track_id
        ):
            raise ValueError("Check independent passage matches")
        rows, excerpts = [], []
        offset = 0
        for m in marks.itertuples():
            tag = m.matched_track_id
            pts = data[data.track_id.eq(tag)].sort_values("source_frame")
            after = pts[pts.x >= gate.x].iloc[0]
            f = steps[m.approx_sample]
            if tag in entries.index:
                status = "counted"
                first = int(entries.loc[tag].upstream)
                last = first + stride
                pair = pts[pts.source_frame.between(first, last)]
                if (
                    len(pair) != 2
                    or not pair.y.between(gate.edge_y, gate.median_y).all()
                    or not pair.x.iloc[0] <= gate.x <= pair.x.iloc[-1]
                ):
                    raise ValueError("Invalid bracket")
            else:
                last = int(after.source_frame)
                head = pts[pts.source_frame < last]
                first = None if head.empty else int(head.source_frame.iloc[-1])
                if first is not None and last - first <= stride:
                    raise ValueError("Inspect a different reason for the missed entry")
                status = "first past line" if first is None else "gap at line"
                begin = max(steps[0], min(first or last, f) - 4 * stride)
                end = min(steps[-1], max(f, last) + 4 * stride)
                excerpts.append((m, pts, status, begin, end, last))
            rows.append(
                (
                    tag,
                    m.visual_cue,
                    f,
                    status,
                    first,
                    last,
                    round(float(after.x - gate.x), 1),
                    len(pts),
                    round(offset / FPS, 3) if status != "counted" else None,
                )
            )
            if status != "counted":
                offset += end - begin + 1
        tab = pd.DataFrame(
            rows,
            columns=[
                "track_id",
                "visual_cue",
                "review_frame",
                "entry",
                "before",
                "after",
                "first_over_px",
                "saved_samples",
                "video_s",
            ],
        )
        tab["before"] = tab.before.astype("Int64")
        print(tab.groupby("entry").size())
        print("Video frames", offset)
        print(pd.crosstab(entries.outcome, entries.missing.gt(0)))
        return tab, excerpts

    def render(excerpts):
        planes = matrices()
        # A constant viewport across all cases; no target-dependent camera motion.
        left, top = gate.x - 114, 65
        mat = window(left, top, 2)
        y0, y1 = [round(2 * (v - top)) for v in (gate.edge_y, gate.median_y)]
        x = round(2 * (gate.x - left))
        job = movie(out / "missed-entries.mp4", W, H, 1)
        try:
            for n, (m, t, status, lo, hi, after) in enumerate(excerpts, 1):
                board = np.full((H, W, 3), BG, np.uint8)
                desc = (
                    "First recorded past the line"
                    if status == "first past line"
                    else "Gap at the line"
                )
                titles(
                    board,
                    [
                        text(
                            20,
                            32,
                            f"{n:02d} / {len(excerpts)}     {m.visual_cue}",
                            24,
                            INK,
                            bold=True,
                        ),
                        text(
                            W - 20,
                            32,
                            f"{clock(lo)}   to   {clock(hi)}",
                            21,
                            LIGHT,
                            "rm",
                        ),
                        text(
                            20,
                            426,
                            f"#{m.matched_track_id}    /    {desc}",
                            25,
                            INK,
                            bold=True,
                        ),
                        text(20, 471, "Left eastbound entry", 20, GOLD),
                        text(308, 471, "Recorded track", 20, MINT),
                        text(
                            W - 20,
                            471,
                            f"First sample beyond the line: frame {after}",
                            20,
                            LIGHT,
                            "rm",
                        ),
                    ],
                )
                stamps = {r.source_frame: np.array([r.x, r.y]) for r in t.itertuples()}
                for i, img in images(range(lo, hi + 1)):
                    a = board[66:386]
                    a[:] = cv2.warpPerspective(
                        img, mat @ planes[i], (W, 320), borderValue=BG
                    )
                    overlay = np.zeros((*a.shape[:2], 4), np.uint8)
                    cv2.line(overlay, (x, y0), (x, y1), ink(GOLD, 0.55), 2, 16)
                    for y in (y0, y1):
                        cv2.line(
                            overlay, (x - 10, y), (x + 10, y), ink(GOLD, 1.0), 4, 16
                        )
                    j = (i - lo) % stride
                    f = i - j
                    if f in stamps:
                        pt = stamps[f]
                        opacity = 1.0
                        if f + stride in stamps:
                            pt = pt + (stamps[f + stride] - pt) * j / stride
                        else:
                            opacity = 1.0 - fade(j / stride)
                        p = tuple(sub((pt - [left, top]) * 2))
                        for tone, w in [(DARK, 6), (MINT, 3)]:
                            cv2.circle(
                                overlay,
                                p,
                                23 << SHIFT,
                                ink(tone, opacity),
                                w,
                                16,
                                SHIFT,
                            )
                    composite(a, overlay)
                    job.stdin.write(board.tobytes())
                print("Excerpt", n, m.matched_track_id, flush=True)
        finally:
            job.stdin.close()
            if job.wait():
                raise IOError("Encoding failed")

    cv2.setNumThreads(2)
    tab, excerpts = check()
    if "--report" in sys.argv:
        tab.to_csv(out / "passages.csv", index=False, mode="x")
    if "--film" in sys.argv:
        render(excerpts)


def run_east_follow():
    """Show every sampled image, with a distinct mark for secondary evidence."""
    import sys

    from east_routes import section, INBOUND, OUTBOUND, dest
    from east_routes import run
    from east_routes import BG, LIGHT, GOLD, INK, W, H, MINT, S, T, clock, output, pixels, line, window, text, titles, cv2, np, pd
    from junction_evidence import alignment

    class Follow:
        def __init__(self, row, tracks, mats):
            self.r = row
            self.mats = mats
            data = tracks[
                tracks.track_id.eq(row.track_id) & tracks.in_sections
            ].sort_values("source_frame")
            self.frames = data.source_frame.tolist()
            self.extra = data.source.eq("redetection").to_numpy()
            self.events = np.flatnonzero(self.extra)
            self.count = data[data.in_sections].source.value_counts()
            xy = data[["x", "y"]]
            self.wide = window(-80, -40, 0.5)
            self.points = pixels(self.wide, xy.values)
            self.xy = xy.values
            # Camera framing can lead the car slightly, but the marker is never smoothed.
            self.centres = (
                xy.rolling(9, center=True, min_periods=1).mean().to_numpy(copy=True)
            )
            self.probes = [section(INBOUND).iloc[0], section(OUTBOUND).iloc[-1]]
            self.centres[:, 0] = self.centres[:, 0].clip(
                self.probes[0].x + 145, self.probes[1].x - 145
            )

        def draw(self, f, raw):
            i = self.frames.index(f)
            m = S @ T @ self.mats[f]
            r = self.r
            frame = np.full((H, W, 3), BG, "uint8")
            strip = frame[70:230]
            strip[:] = cv2.warpPerspective(
                raw, self.wide @ m, (W, len(strip)), borderValue=BG
            )
            for probe in self.probes:
                a, b = pixels(
                    self.wide, [[probe.x, probe.edge_y], [probe.x, probe.median_y]]
                )
                line(strip, np.int32([a, b]), INK, 2)
            p = self.points[: i + 1]
            for run_pts in np.split(
                p, np.flatnonzero(np.diff(self.extra[: i + 1])) + 1
            ):
                if len(run_pts) > 1:
                    line(strip, run_pts, MINT, 2)
            for j in self.events[self.events <= i]:
                cv2.circle(strip, p[j], 6, BG, -1, 16)
                cv2.circle(strip, p[j], 4, GOLD, -1, 16)
            colour = GOLD if self.extra[i] else MINT
            cv2.circle(strip, p[-1], 8, BG, -1, 16)
            cv2.circle(strip, p[-1], 6, colour, -1, 16)

            x, y = self.centres[i]
            close = window(x - 320, y - 121, 2.5)
            pane = frame[288:893]
            pane[:] = cv2.warpPerspective(
                raw, close @ m, (W, len(pane)), borderValue=BG
            )
            ((cx, cy),) = pixels(close, [self.xy[i]])
            for sx in [-1, 1]:
                for sy in [-1, 1]:
                    corner = np.array([cx + sx * 110, cy + sy * 65])
                    pts = np.int32(
                        [corner - [sx * 27, 0], corner, corner - [0, sy * 22]]
                    )
                    line(pane, pts, colour, 4)
            label = (
                "Left approach"
                if f < r.entry
                else "Junction"
                if f <= r.exit
                else "Eastbound exit"
            )
            stamp = lambda j: round(25 + (W - 50) * j / (len(self.frames) - 1))
            cv2.line(frame, (25, 900), (W - 25, 900), (88, 84, 72), 4)
            cv2.line(frame, (25, 900), (stamp(i), 900), MINT, 4)
            for j in self.events:
                cv2.line(frame, (stamp(j), 894), (stamp(j), 906), GOLD, 7)
            cv2.circle(frame, (stamp(i), 900), 6, colour, -1, 16)
            status = "Secondary detection" if self.extra[i] else "Tracker observation"
            summary = f"Between outer sections:   {self.count.get('tracker', 0)} tracked   +   {self.count.get('redetection', 0)} re-detected"
            labels = [
                text(
                    22, 35, f"Eastbound    /    Track {r.track_id}", 29, INK, bold=True
                ),
                text(
                    W - 22,
                    35,
                    f"Baner Road      /      {clock(f)}      /      Frame {f}",
                    22,
                    LIGHT,
                    "rm",
                ),
                text(22, 259, "Upstream section", 21, LIGHT),
                text(W // 2, 259, label, 24, MINT, "mm", True),
                text(W - 22, 259, "Downstream section", 21, LIGHT, "rm"),
                text(22, 932, status, 23, colour, bold=True),
                text(W // 2, 932, summary, 22, INK, "mm"),
                text(W - 22, 932, "Source samples    /    5 Hz", 21, LIGHT, "rm"),
            ]
            titles(frame, labels)
            return frame

    def main(preview):
        cv2.setNumThreads(2)
        tracks = pd.read_csv(dest / "evidence.csv")
        spans = pd.read_csv(dest / "candidates.csv")
        mats = alignment(run)
        for row in spans[spans.track_id.isin(tracks.track_id)].itertuples():
            view = Follow(row, tracks, mats)
            around = {view.frames[i + d] for i in view.events for d in [-1, 0, 1]}
            picks = sorted(
                {
                    view.frames[0],
                    row.entry,
                    row.exit,
                    view.frames[-1],
                    int(row.downstream),
                    view.frames[len(view.frames) // 2],
                }
                | around
            )
            name = f"follow-{row.track_id}"
            output(name, picks if preview else view.frames, view.draw, preview, picks)
            print(name, len(view.frames))

    main("--preview" in sys.argv)


def run_east_review():
    """Inspect the ends of the incomplete IDs and simultaneous lookalikes. No relinking."""
    from itertools import combinations

    from east_routes import BG, GOLD, INK, LIGHT, S, T, cv2, np, pd, dest, run, alignment, stride, text, titles, tracks, transform, window
    from east_routes import images, save
    from junction_evidence import collapse

    def montage(ends, matrices):
        tile_w, tile_h = 360, 180
        dt = 2 * stride
        height = tile_h + 44
        n = (len(ends) + 1) // 2
        board = np.full((n * height + 75, tile_w * 4 + 50, 3), BG, "uint8")
        labels = [
            text(
                20,
                36,
                "Left approach    /    Last observation of each incomplete ID",
                27,
                INK,
                bold=True,
            ),
            text(
                board.shape[1] - 22,
                36,
                "Same view 0.4 s later on the right",
                21,
                LIGHT,
                "rm",
            ),
        ]
        jobs = {}
        for j, row in enumerate(ends.itertuples()):
            y = 75 + (j % n) * height
            x = 10 + (j // n) * (2 * tile_w + 30)
            z = window(row.last_x - tile_w / 4, row.last_y - tile_h / 4, 2)
            labels.append(
                text(
                    x + 8,
                    y + tile_h + 17,
                    f"ID {row.track_id}      /      {row.kind}      /      Frame {row.last}",
                    19,
                    INK,
                )
            )
            for d in [0, 1]:
                jobs.setdefault(row.last + d * dt, []).append((x + d * tile_w, y, z, d))
        for f, raw in images(jobs):
            for x, y, z, d in jobs[f]:
                pane = board[y : y + tile_h, x : x + tile_w]
                pane[:] = cv2.warpPerspective(
                    raw, z @ S @ T @ matrices[f], (tile_w, tile_h), borderValue=BG
                )
                if not d:
                    cv2.circle(pane, (tile_w // 2, tile_h // 2), 34, BG, 5, 16)
                    cv2.circle(pane, (tile_w // 2, tile_h // 2), 34, GOLD, 3, 16)
        titles(board, labels)
        save(dest / "early.jpg", board)

    def coincidences(data, matrices):
        # Review only. Close centres are not a merge rule. Inspect the source box
        # geometries as well as the tracker and show which hypotheses are present.
        found = []
        for f, g in data.groupby("source_frame"):
            for a, b in combinations(g.itertuples(), 2):
                delta = np.hypot(a.x - b.x, a.y - b.y)
                if delta > 2:
                    continue
                raw = np.load(run / f"{f}.npy")
                xy = transform(S @ T @ matrices[f], (raw[:, :2] + raw[:, 2:4]) / 2)
                near = raw[np.hypot(xy[:, 0] - a.x, xy[:, 1] - a.y) < 10]
                _, exact = collapse(near)
                found.append(
                    dict(
                        source_frame=f,
                        id1=a.track_id,
                        id2=b.track_id,
                        separation_px=delta,
                        proposals=len(near),
                        identical_geometry=len(exact),
                        classes=" ".join(map(str, near[:, 5].astype(int))),
                    )
                )
        df = pd.DataFrame(found)
        df.to_csv(dest / "coincident.csv", index=False, float_format="%.6f")
        print(df.to_string(index=False))

    cv2.setNumThreads(2)
    entries = pd.read_csv(dest / "entrants.csv")
    k = tracks()
    mats = alignment(run)
    coincidences(k[k.track_id.isin(entries.track_id)], mats)
    montage(entries[entries.outcome.eq("ends early")].sort_values("last_x"), mats)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "east_entry_check": run_east_entry_check,
        "east_follow": run_east_follow,
        "east_review": run_east_review,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
