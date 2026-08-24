"""Junction films: run one study per process; see README for inputs."""


def run_junction_box_video():
    """Raw-camera A/B of the duplicate-box failure. No splice across the two IDs."""
    import sys
    from junction_video import (
        np,
        pd,
        cv2,
        images,
        S,
        T,
        from_frame,
        blend_mat,
        movie,
        text,
        titles,
        save,
        W,
        H,
        TOP,
        VH,
        RATE,
        GOLD,
        TEAL,
        ORANGE,
        INK,
        LIGHT,
        BG,
        stamp,
        stride,
    )
    from junction_evidence import trial, returns, dest
    from junction_evidence import alignment
    from road_base import pixels, line, fit

    PANEL = W // 2 - 2

    class Pair:
        def __init__(self):
            choices = pd.read_csv(trial / "crossings.csv")
            (r,) = choices[
                (choices.status == "new") & choices.passes_return_test.eq(True)
            ].itertuples()
            old = pd.read_csv(returns / f"input-{r.clip}.csv")
            alt = pd.read_csv(trial / f"input-{r.clip}.csv")
            full = alt[alt.piece == r.piece]
            first = max(r.entry_frame - 5 * stride, full.source_frame.min())
            last = min(r.exit_frame + 5 * stride, full.source_frame.max())
            full = full[full.source_frame.between(first, last)]
            # Find fragments only for this visual comparison. Their IDs and positions
            # are never read by either tracker or the movement matcher.
            near = old.merge(
                full[["source_frame", "x", "y"]],
                on="source_frame",
                suffixes=("", "_alt"),
            )
            common = near[np.hypot(near.x - near.x_alt, near.y - near.y_alt) < 8]
            self.before = [
                from_frame(s, c)
                for (_, s), c in zip(
                    sorted(
                        common.groupby("piece"), key=lambda g: g[1].source_frame.min()
                    ),
                    [GOLD, ORANGE],
                    strict=True,
                )
            ]
            self.after = from_frame(full, TEAL)
            self.first, self.last, self.clip = int(first), int(last), r.clip
            self.at = self.before[0].time[-1]
            if self.at != self.before[-1].time[0] or set(common.source_frame) != set(
                full.source_frame
            ):
                raise ValueError("Unexpected overlap or missing evidence")
            raw = np.load(returns / f"{self.at}.npy")
            boxes = pd.read_csv(trial / "identical.csv")
            obs = pd.read_csv(returns / "tracks.csv")
            obs = obs[
                (obs.source_frame == self.at)
                & obs.track_id.isin(t.track for t in self.before)
            ]
            b = boxes[(boxes.frame == self.at) & (boxes["clip"] == r.clip)]
            err = np.hypot(
                (b.x1 + b.x2) / 2 - obs.x.mean(), (b.y1 + b.y2) / 2 - obs.y.mean()
            )
            row = b.loc[err.idxmin()]
            groups = raw[
                (raw[:, :4] == row[["x1", "y1", "x2", "y2"]].values).all(axis=1)
            ]
            if len(obs) != 2 or err.min() > 4 or set(groups[:, 5]) != {2, 6}:
                raise ValueError("Frame is not the duplicate being diagnosed")
            self.mat = fit(self.after.xy, PANEL, VH, 101)
            self.cam = alignment(returns)

        def frame(self, raw, f):
            im = np.full((H, W, 3), BG, np.uint8)
            mat = self.mat @ S @ T @ blend_mat(self.cam, f, self.first)
            view = cv2.warpPerspective(raw, mat, (PANEL, VH))
            left, right = im[TOP : TOP + VH, :PANEL], im[TOP : TOP + VH, -PANEL:]
            left[:] = view
            right[:] = view
            first, second = self.before
            if f > self.at:
                line(left, pixels(self.mat, first.xy), first.color, 2)
            for t in self.before:
                t.render(left, f, self.mat, True)
            self.after.render(right, f, self.mat, True)
            status = (
                f"ID {first.track}"
                if f < self.at
                else f"IDs {first.track} and {second.track}"
                if f == self.at
                else f"ID {second.track}   /   new track"
            )
            sub = (
                f"Same source    /    {stamp(f)}"
                if f < self.at
                else f"ID split at frame {self.at}    /    {stamp(f)}"
            )
            titles(
                im,
                [
                    text(30, 35, "Original detections", 33, INK, bold=True),
                    text(
                        W // 2 + 30,
                        35,
                        "Exact duplicates collapsed",
                        33,
                        INK,
                        bold=True,
                    ),
                    text(30, H - 68, sub, 22, LIGHT),
                    text(
                        30,
                        H - 32,
                        status,
                        32,
                        first.color if f < self.at else second.color,
                        bold=True,
                    ),
                    text(
                        W // 2 + 30,
                        H - 68,
                        f"Same tracker    /    {stamp(f)}",
                        22,
                        LIGHT,
                    ),
                    text(
                        W // 2 + 30,
                        H - 32,
                        f"ID {self.after.track}   /   continuous",
                        32,
                        TEAL,
                        bold=True,
                    ),
                ],
            )
            return im

        def render(self, preview):
            if preview:
                for f, raw in images([self.at - 12, self.at, self.at + 78]):
                    save(trial / f"pair-{f}.jpg", self.frame(raw, f))
                return
            enc = movie(dest / "box-pair.mp4", W, H, RATE)
            count = 0
            try:
                for f, raw in images(range(self.first, self.last + 1, RATE)):
                    enc.stdin.write(self.frame(raw, f).tobytes())
                    count += 1
            finally:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("Pair encoder")
            pd.DataFrame(
                [[self.clip, self.first, f, 0, count, self.at]],
                columns="clip first last offset frames split".split(),
            ).to_csv(dest / "box-pair.csv", index=False)
            print(count, "frames, split at", self.at, (self.at - self.first) // RATE)

    cv2.setNumThreads(2)
    Pair().render("--preview" in sys.argv)


def run_junction_exit():
    """Seek independent heading observations at a one-example branch. No assignment of sides."""
    import json
    import sys
    from junction_geometry import original
    from junction_evidence import boxes_windows as windows, stride
    from junction_geometry import dest, np, pd, cv2, out, images, save, stabilization, transform
    from junction_geometry import line, TO_EN, cal
    from junction_evidence import alignment
    from junction_video import (
        W,
        H,
        TOP,
        VH,
        TEAL,
        SKY,
        GOLD,
        INK,
        frame_transform,
        scene,
        from_frame,
        dashboard,
        blend_mat,
        movie,
        RATE,
    )
    from road_metrics import turn
    from approach_routes import width_prior

    def unit(x):
        return x / np.linalg.norm(x)

    def compass(v):
        return np.degrees(np.arctan2(*v)) % 360

    def axis(p):
        xy = transform(TO_EN, p[["x", "y"]].values)
        return unit(xy[-1] - xy[0])

    def passages(k, path, fraction):
        # Build a search rectangle, NOT an estimate of road width, from the single
        # observed exit. Test other clips for displacement across the same stations.
        a, b = path[["x", "y"]].values[[0, -1]]
        e = unit(b - a)
        along = (k[["x", "y"]].values - a) @ e
        across = (k[["x", "y"]].values - a) @ np.array([-e[1], e[0]])
        length = np.linalg.norm(b - a)
        ok = (
            (along >= 0) & (along <= length) & (abs(across) <= width_prior() * fraction)
        )
        t = k[ok & ~k.class_name.isin(["person", "bicycle"])].copy()
        t["station"], t["normal"] = along[t.index], across[t.index]
        t = t.sort_values(["piece", "source_frame"])
        block = t.piece.ne(t.piece.shift()) | t.source_frame.diff().ne(stride)
        for _, g in t.groupby(block.cumsum()):
            if (
                len(g) < 4
                or g.station.min() > 0.2 * length
                or g.station.max() < 0.8 * length
            ):
                continue
            ds, dt = (
                g[["station", "normal"]].values[-1] - g[["station", "normal"]].values[0]
            )
            if abs(ds) < 0.6 * length or abs(ds) < 0.7 * abs(dt):
                continue
            if (g.station.diff().dropna() * np.sign(ds) <= 0).any():
                continue
            yield "out" if ds > 0 else "in", g

    def study():
        k, _, _ = original()
        events = pd.read_csv(out / "movements.csv")
        (case,) = events[
            (events.model == "road") & ~events.counted & (events.status == "continuous")
        ].itertuples()
        reference = k[k.path_id.eq(case.path_id)]
        path = reference[
            reference.link.eq(case.destination) & reference.travel.eq("out")
        ]
        if not path.source_frame.diff().dropna().eq(stride).all():
            raise ValueError("Reference fragmented")
        orig = pd.read_csv(out / "headings.csv")
        (h,) = orig[orig.link.eq(case.origin) & orig.travel.eq("in")].heading_deg
        entry = np.array([np.sin(np.radians(h)), np.cos(np.radians(h))])
        files = [("main", "out", path, reference, stabilization())]
        audit = []
        for folder, clip, _ in windows():
            z = pd.read_csv(folder / f"input-{clip}.csv")
            for fraction in (0.35, 0.5, 0.75):
                for travel, g in passages(z, path, fraction):
                    audit.append(
                        [
                            clip,
                            g.track_id.iloc[0],
                            travel,
                            fraction,
                            len(g),
                            compass(axis(g)),
                            g.source_frame.iloc[0],
                            g.source_frame.iloc[-1],
                        ]
                    )
                    if fraction == 0.5:
                        files.append(
                            (
                                str(clip),
                                travel,
                                g,
                                z[z.piece == g.piece.iloc[0]],
                                alignment(folder),
                            )
                        )
        table = pd.DataFrame(
            audit, columns="clip track_id travel half_width n course first last".split()
        )
        table.to_csv(dest / "exit-widths.csv", index=False, float_format="%.5f")
        features, rows = [], []
        for name, d, g, whole, mats in files:
            u = axis(g)
            cls, angle = turn(entry, u)
            v = dict(
                clip=name,
                direction=d,
                track=int(g.track_id.iloc[0]),
                course_deg=float(compass(u)),
                compared_to_original=turn(axis(path), u)[1],
                movement=cls if d == "out" else None,
                angle_from_A=angle if d == "out" else None,
                first=int(g.source_frame.iloc[0]),
                last=int(g.source_frame.iloc[-1]),
                observations=len(g),
            )
            rows.append(v)
            features.append(line(g, "branch heading only", **v))
        old = json.loads((out / "network.geojson").read_text())
        layer = dict(
            type="FeatureCollection",
            calibration=cal,
            attribution=old["attribution"],
            name="Supplementary gate evidence only",
            features=features,
        )
        (dest / "exit.geojson").write_text(
            json.dumps(layer, allow_nan=False, separators=(",", ":"))
        )
        summary = pd.DataFrame(rows)
        summary.to_csv(dest / "exit.csv", index=False, float_format="%.5f")
        print(summary.round(1).to_string(index=False))
        print(table.groupby(["half_width", "travel"]).size().to_dict())
        return files

    def video(files, preview):
        enc = None if preview else movie(dest / "side-b.mp4", W, H, RATE)
        rows, count = [], 0
        try:
            for clip, d, g, p, mats in files:
                lo, hi = g.source_frame.iloc[[0, -1]]
                q = p[p.source_frame.between(lo - 8 * stride, hi + 4 * stride)]
                first, last = q.source_frame.iloc[[0, -1]]
                c = GOLD if clip == "main" else TEAL if d == "out" else SKY
                tr = from_frame(q, c)
                mid = (tr.xy.min(axis=0) + tr.xy.max(axis=0)) / 2
                mat = frame_transform(
                    *mid, max(610, (np.ptp(tr.xy[:, 1]) + 145) * W / VH)
                )
                start = count
                seq = [(lo + hi) // 2] if preview else range(first, last + 1, RATE)
                for f, raw in images(seq):
                    im = scene(raw, blend_mat(mats, f, first), mat)
                    tr.render(im[TOP : TOP + VH], f, mat, True)
                    label = (
                        "Original observation"
                        if clip == "main"
                        else "Separate exit"
                        if d == "out"
                        else "Opposite direction"
                    )
                    dashboard(
                        im,
                        "Side B    /    " + label,
                        "Source time",
                        f,
                        [
                            ("Track", str(tr.track), c),
                            (
                                "Direction",
                                "Out of junction" if d == "out" else "Into junction",
                                c,
                            ),
                            (
                                "Measured heading",
                                f"{compass(axis(g)):.1f} degrees",
                                INK,
                            ),
                            (
                                "Exit support",
                                "Outbound" if d == "out" else "Not used",
                                c,
                            ),
                        ],
                    )
                    if preview:
                        save(dest / f"exit-{clip}-{tr.track}.jpg", im)
                    else:
                        enc.stdin.write(im.tobytes())
                    count += 1
                rows.append([clip, first, f, start, count - start])
        finally:
            if enc:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("Exit encoder")
        if not preview:
            pd.DataFrame(rows, columns="clip first last offset frames".split()).to_csv(
                dest / "side-b.csv", index=False
            )

    cv2.setNumThreads(2)
    objects = study()
    if "--preview" in sys.argv or "--video" in sys.argv:
        video(objects, "--preview" in sys.argv)


def run_junction_right():
    """Synchronized check of the four right turns. Read the actual exported map back in."""
    import json
    import sys
    from approach_views import en
    from approach_rules import BAND_GUARD
    from junction_geometry import box
    from junction_geometry import A
    from junction_video import (
        np,
        pd,
        cv2,
        images,
        dest,
        stabilization,
        S,
        T,
        save,
        movie,
        W,
        H,
        VH,
        TOP,
        RATE,
        from_frame,
        TEAL,
        SKY,
        GOLD,
        ORANGE,
        INK,
        LIGHT,
        DARK,
        BG,
        text,
        titles,
        line,
        pixels,
        dashboard,
    )
    from road_base import fit

    LEFT = 1000
    WIDTH, MAP_H = W - LEFT - 4, 344

    def arm(name):
        return "A" if name == A else name.split("-")[0]

    def strip_path(feature):
        g = feature["geometry"]
        coords = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"]
        return cv2.perspectiveTransform(en(coords).astype(float)[None], S)[0]

    class Turns:
        def __init__(self):
            data = json.loads((dest / "junction.geojson").read_text())
            routes = [
                (f["properties"], strip_path(f))
                for f in data["features"]
                if f["properties"]["role"] == "observed crossing"
                and f["properties"]["movement"] == "right"
            ]
            routes.sort(key=lambda pair: pair[0]["entry_frame"])
            obs = pd.read_csv(dest / "samples.csv")
            self.routes = []
            self.mats = stabilization()
            for (e, xy), colour in zip(
                routes, [TEAL, SKY, ORANGE, (244, 153, 236)], strict=True
            ):
                z = obs[obs.piece.eq(e["piece"])]
                middle = z[z.source_frame.between(e["entry_frame"], e["exit_frame"])]
                np.testing.assert_allclose(middle[["x", "y"]], xy, atol=0.03, rtol=0)
                side = "in" if e["origin"] == A else "out"
                if e["origin"] != A and e["destination"] != A:
                    raise ValueError("Not a side-A route")
                a, b = [e[side + "_opening_" + key] for key in ("min", "max")]
                self.routes.append((e, xy, from_frame(z, colour), a, b))
            all_points = np.vstack([row[2].xy for row in self.routes])
            self.mat = fit(all_points, LEFT, VH, 97)
            self.map = fit(all_points, WIDTH, MAP_H, 62)
            self.lo = min(r.time[0] for _, _, r, _, _ in self.routes)
            self.hi = max(r.time[-1] for _, _, r, _, _ in self.routes)
            self.panel = self.backdrop(data)

        def backdrop(self, data):
            surface = cv2.imread(str(dest / "surface.png"), 0)
            shift = np.array([[1.0, 0, box[0]], [0, 1.0, box[1]], [0.0, 0.0, 1.0]])
            board = np.full((VH, WIDTH, 3), BG, np.uint8)
            m = board[:MAP_H]
            ref = cv2.warpPerspective(surface, self.map @ shift, (WIDTH, MAP_H))
            m[:] = cv2.addWeighted(
                m, 0.9, cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR), 0.31, 0
            )
            for f in data["features"]:
                props = f["properties"]
                if props["role"] == "estimated link":
                    line(m, pixels(self.map, strip_path(f)), (126, 125, 120), 1, False)
                if props["role"] == "gate reference" and props["link"] == A:
                    line(m, pixels(self.map, strip_path(f)), GOLD, 1, False)
            labels = [
                text(18, 21, "NW", 17, INK, bold=True),
                text(WIDTH - 18, 21, "SE", 17, INK, "rm", True),
                text(
                    18,
                    MAP_H - 18,
                    "Map fit: OpenStreetMap contributors / ODbL",
                    14,
                    INK,
                ),
            ]
            for e, xy, tr, a, b in self.routes:
                line(m, pixels(self.map, xy), tr.color, 2)
            head = MAP_H + 34
            labels += [
                text(21, head, "Position across opening A", 25, INK, bold=True),
                text(
                    21,
                    head + 32,
                    "Four observations and all reference widths",
                    18,
                    LIGHT,
                ),
            ]
            x0, x1 = 119, 449

            def axis(u):
                return int(round(x0 + (x1 - x0) * u))

            y0 = head + 77
            cv2.rectangle(
                board,
                (axis(0.5 - BAND_GUARD), y0),
                (axis(0.5 + BAND_GUARD), y0 + 175),
                (42, 54, 62),
                -1,
            )
            for i, (e, _, tr, a, b) in enumerate(self.routes):
                y = y0 + 21 + 44 * i
                cv2.line(board, (x0, y), (x1, y), (85, 86, 82), 2, 16)
                cv2.line(board, (axis(a), y), (axis(b), y), tr.color, 7, 16)
                labels.extend(
                    [
                        text(24, y, f"ID {tr.track}", 19, tr.color, bold=True),
                        text(
                            WIDTH - 17,
                            y,
                            f"{100 * a:.1f} - {100 * b:.1f}%",
                            18,
                            INK,
                            "rm",
                        ),
                    ]
                )
            inside = sum(
                a <= 0.5 + BAND_GUARD and b >= 0.5 - BAND_GUARD
                for _, _, _, a, b in self.routes
            )
            labels.extend(
                [
                    text(x0, y0 + 199, "NW", 16, LIGHT, "mm"),
                    text(x1, y0 + 199, "SE", 16, LIGHT, "mm"),
                    text(
                        axis(0.5),
                        y0 + 199,
                        f"{0.5 - BAND_GUARD:.0%} to {0.5 + BAND_GUARD:.0%}",
                        16,
                        GOLD,
                        "mm",
                    ),
                    text(
                        21,
                        VH - 33,
                        f"{inside} of {len(self.routes)} overlap the uncertain middle.",
                        21,
                        INK,
                        bold=True,
                    ),
                ]
            )
            titles(board, labels)
            return board

        def shot(self, f, raw):
            film = np.full((H, W, 3), BG, np.uint8)
            view = film[TOP : TOP + VH, :LEFT]
            view[:] = cv2.warpPerspective(
                raw, self.mat @ S @ T @ self.mats[f], (LEFT, VH)
            )
            panel = film[TOP : TOP + VH, -WIDTH:]
            panel[:] = self.panel
            entries = []
            for e, _, tr, a, b in self.routes:
                tr.render(view, f, self.mat)
                if tr.time[0] <= f <= tr.time[-1]:
                    xy = [np.interp(f, tr.time, row) for row in tr.xy.T]
                    point = pixels(self.map, [xy])[0]
                    cv2.circle(panel, point, 9, DARK, -1, 16)
                    cv2.circle(panel, point, 6, tr.color, -1, 16)
                state = (
                    "Before entry"
                    if f < tr.time[0]
                    else "Approach"
                    if f < e["entry_frame"]
                    else "Crossing"
                    if f < e["exit_frame"]
                    else "Completed"
                )
                entries.append(
                    (
                        f"ID {tr.track}   /   {arm(e['origin'])} to {arm(e['destination'])}",
                        state,
                        tr.color,
                    )
                )
            dashboard(
                film,
                "Right turns    /    Side A",
                "Baner Road     /     Source time",
                f,
                entries,
            )
            return film

        def render(self, preview):
            if preview:
                for f, raw in images(
                    [int((self.lo + self.hi) // 2), self.lo + 6, self.hi - 6]
                ):
                    save(dest / f"right-{f}.jpg", self.shot(f, raw))
                    print("Inspection", f)
                return
            enc = movie(dest / "right-turns.mp4", W, H, RATE)
            count = 0
            try:
                for f, raw in images(range(self.lo, self.hi + 1, RATE)):
                    enc.stdin.write(self.shot(f, raw).tobytes())
                    count += 1
            finally:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("Rights encoder")
            pd.DataFrame(
                [["rights", self.lo, f, 0, count]],
                columns="scene first last offset frames".split(),
            ).to_csv(dest / "right-turns.csv", index=False)

    cv2.setNumThreads(2)
    Turns().render("--preview" in sys.argv)


def run_junction_transfer_video():
    """Separate, time-indexed views of the held-out movement checks and the returns."""
    from functools import lru_cache
    import sys

    from junction_video import (
        W,
        H,
        TOP,
        VH,
        RATE,
        COLORS,
        TEAL,
        ORANGE,
        SKY,
        GOLD,
        INK,
        np,
        pd,
        cv2,
        save,
        images,
        movie,
        frame_transform,
        scene,
        blend_mat,
        from_frame,
        turn_name,
        dashboard,
    )
    from junction_evidence import stress, extra, returns, stride, alignment
    from junction_geometry import dest

    @lru_cache(maxsize=6)
    def data(folder, clip):
        src = pd.read_csv(folder / f"input-{clip}.csv")
        meta = pd.read_csv(dest / "additional.csv")
        return src, meta[meta["clip"].eq(clip)]

    def source(row, src, pad):
        return src[
            src.piece.eq(row.piece)
            & src.source_frame.between(
                row.entry_frame - pad * stride, row.exit_frame + pad * stride
            )
        ].sort_values("source_frame")

    def selection(clip, folder, only_returns):
        k, events = data(folder, clip)
        first, last = k.source_frame.min(), k.source_frame.max()
        if only_returns:
            events = events[events.same_arm & events.passes_return_test.eq(True)]
            if not len(events):
                return None
        traces = []
        for r in events.itertuples():
            colour = COLORS[turn_name(r.origin, r.destination)]
            if only_returns:
                colour = (TEAL, GOLD, SKY, ORANGE)[len(traces) % 4]
            traces.append(from_frame(source(r, k, 5 if only_returns else 3), colour))
        if only_returns:
            pts = np.vstack([t.xy for t in traces])
            first, last = (
                min(t.time[0] for t in traces),
                max(t.time[-1] for t in traces),
            )
            mid = (pts.min(axis=0) + pts.max(axis=0)) / 2
            dx, dy = np.ptp(pts, axis=0)
            width = max(dx + 196, (dy + 142) * W / VH, 575)
            mat = frame_transform(*mid, width)
        else:
            mat = frame_transform(1820, 164, 1136)
        return clip, folder, first, last, events, traces, mat, only_returns

    def shot(spec, raw, mats, f):
        clip, folder, first, last, events, traces, mat, only_returns = spec
        im = scene(raw, blend_mat(mats, f, first), mat)
        for tr in traces:
            tr.render(im[TOP : TOP + VH], f, mat, only_returns)
        if only_returns:
            desc = "Two riders" if len(traces) == 2 else "Separate clip"
            status = "NW inbound to NW outbound"
            entries = []
            for t in traces:
                name = "Entering"
                if f < t.time[0]:
                    name = "Approaching"
                elif f > t.time[-1]:
                    name = "Exited"
                elif f >= t.time[np.argmax(t.xy[:, 0])]:
                    name = "Returning"
                entries.append((f"Track {t.track}", name, t.color))
            entries.append(("Map evidence", "Same-arm return", INK))
            dashboard(im, "U-turn    /    " + desc, status, f, entries)
        else:
            h = events[events.exit_frame <= f]
            moves = [turn_name(r.origin, r.destination) for r in h.itertuples()]
            title = (
                "Separate time check" if folder == extra else "Side-road stress check"
            )
            stats = [
                ("Through", moves.count("through"), COLORS["through"]),
                ("Left", moves.count("left"), COLORS["left"]),
                ("Right", moves.count("right"), COLORS["right"]),
                ("U-turn", moves.count("returning"), GOLD),
            ]
            dashboard(
                im,
                title,
                f"Clip {clip} s     /     Source time",
                f,
                [(name, str(n), c) for name, n, c in stats]
                + [("Completed", str(len(h)), INK)],
            )
        return im

    def render(preview):
        jobs = {
            "time-transfer": [
                selection(i, folder, False)
                for i, folder in [(110, extra), (245, extra), (220, stress)]
            ],
            "u-turns": [
                selection(i, folder, True)
                for i, folder in [(220, stress), (0, returns), (68, returns)]
            ],
        }
        for name, group in jobs.items():
            group = [spec for spec in group if spec is not None]
            if not group:
                raise ValueError("No qualifying paths")
            target = dest / (name + ".mp4")
            enc = None if preview else movie(target, W, H, RATE)
            records = []
            count = 0
            try:
                for spec in group:
                    clip, folder, start, stop, *_ = spec
                    mats = alignment(folder)
                    if preview:
                        f = (start + stop) // 2
                        im = shot(spec, next(images([f]))[1], mats, f)
                        save(dest / f"{name}-{clip}.jpg", im)
                        continue
                    n = count
                    for f, raw in images(range(start, stop + 1, RATE)):
                        enc.stdin.write(shot(spec, raw, mats, f).tobytes())
                        count += 1
                    records.append([clip, start, f, n, count - n])
                    print(name, clip, n, count - n, flush=True)
            finally:
                if enc:
                    enc.stdin.close()
                    if enc.wait():
                        raise RuntimeError(name)
            if records:
                pd.DataFrame(
                    records, columns="clip first last offset frames".split()
                ).to_csv(dest / f"{name}.csv", index=False)

    cv2.setNumThreads(2)
    render("--preview" in sys.argv)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "junction_box_video": run_junction_box_video,
        "junction_exit": run_junction_exit,
        "junction_right": run_junction_right,
        "junction_transfer_video": run_junction_transfer_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
