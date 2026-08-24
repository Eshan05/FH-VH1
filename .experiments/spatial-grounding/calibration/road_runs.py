"""Road runs: run one study per process; see README for inputs."""


def run_road_audit():
    """Compare the replay to visual marks. This module is never used by the estimator."""
    from road_base import pd, np, root, out, src, strip_matrix, transform, en
    from road_metrics import FPS

    def marks(k):
        # Independent vehicle marks from the rectified colour frames, before scoring.
        m = pd.read_csv(root / "road_lane_checks.csv")
        strip, _, _ = strip_matrix(16)
        k[["x", "y"]] = transform(strip, en(k[["lon", "lat"]]))
        records = []
        used = set()
        for a in m.itertuples(index=False):
            candidates = k[k.source_frame.eq(a.source_frame)]
            error = np.hypot(candidates.x - a.x, candidates.y - a.y)
            r = candidates.loc[error.idxmin()]
            rec = a._asdict()
            rec["error_px"] = error.min()
            rec["observed_dx"] = a.next_x - a.prev_x
            if rec["error_px"] <= 24:
                key = (a.source_frame, r.track_id)
                if key in used:
                    raise ValueError("Duplicate manual match")
                used.add(key)
                rec.update(
                    track_id=r.track_id,
                    lane=r.lane,
                    measured_kmh=r.speed_kmh,
                    assigned_class=r.class_name,
                )
                ends = k[
                    k.piece.eq(r.piece)
                    & k.source_frame.isin([a.source_frame - 36, a.source_frame + 30])
                ]
                if len(ends) == 2:
                    rec["measured_dx"] = ends.x.iloc[-1] - ends.x.iloc[0]
                    rec["longitudinal_kmh"] = rec["observed_dx"] / 16 * FPS / 66 * 3.6
            records.append(rec)
        return pd.DataFrame(records)

    def historical(k):
        checks = pd.read_csv(src.parent / "margin-flow/checks.csv")
        merged = pd.read_csv(src / "merged.csv")
        lookup = {
            (r.source_frame, int(i)): r.track_id
            for r in merged.itertuples()
            for i in r.members.split()
        }
        rows = checks.rename(columns={"frame": "source_frame"})
        rows["current"] = [
            lookup.get((r.source_frame, r.track_id), r.track_id)
            for r in rows.itertuples()
        ]
        other = k[["source_frame", "track_id", "lane"]].rename(
            columns={"track_id": "current"}
        )
        return rows.merge(
            other, on=["source_frame", "current"], how="left", validate="m:1"
        )

    def check():
        k = pd.read_csv(out / "positions.csv")
        for name, table in [("new", marks(k)), ("previous", historical(k))]:
            table["result"] = np.select(
                [table.lane.isna(), table.lane.eq(table.expected)],
                ["unassigned", "match"],
                "conflict",
            )
            table.to_csv(
                out / ("audit-" + name + ".csv"), index=False, float_format="%.3f"
            )
            print(
                name,
                table.result.value_counts().to_dict(),
                table.track_id.nunique(),
                "IDs",
            )
            print(table[table.result.ne("match")].to_string(index=False))
            if "measured_dx" in table:
                error = (table.observed_dx - table.measured_dx).abs().dropna()
                print(
                    "Displacement px", len(error), np.percentile(error, [50, 90, 100])
                )
                delta = (table.measured_kmh - table.longitudinal_kmh).abs().dropna()
                print(
                    "Longitudinal vs fitted speed |difference| km/h",
                    len(delta),
                    np.percentile(delta, [50, 90, 100]),
                )

    check()


def run_road_check_views():
    """Frozen visual checks. No detector output, movement or queue labels drawn here."""
    from road_base import np, cv2, out, stabilization, strip_matrix, T, capfile, cal

    def patches():
        camera = cv2.VideoCapture(str(capfile))
        mats = stabilization()
        road_to_strip, _, height = strip_matrix(16)
        frames = [cal["reference_frame"] + n * 6 for n in (14, 69, 132)]
        try:
            for frame in frames:
                crop = []
                camera.set(1, frame - 36)
                for index in range(frame - 36, frame + 31):
                    if index not in (frame - 36, frame, frame + 30):
                        if not camera.grab():
                            raise IOError(index)
                        continue
                    ok, image = camera.read()
                    if not ok:
                        raise IOError(index)
                    topdown = cv2.warpPerspective(
                        image, road_to_strip @ T @ mats[index], (1536, height)
                    )
                    crop.append(topdown[:256, :])
                sheet = np.vstack(crop)
                for i, stamp in enumerate([frame - 36, frame, frame + 30]):
                    y = i * 256
                    for x in range(0, 1536, 50):
                        cv2.line(sheet, (x, y + 230), (x, y + 239), (25, 25, 25), 1)
                        if x % 100 == 0:
                            cv2.putText(
                                sheet,
                                str(x),
                                (x - 11, y + 252),
                                0,
                                0.45,
                                (0, 0, 0),
                                1,
                                16,
                            )
                    cv2.putText(
                        sheet, str(stamp), (15, y + 40), 0, 0.72, (255, 255, 255), 2, 16
                    )
                if not cv2.imwrite(str(out / f"check-{frame}.jpg"), sheet):
                    raise IOError(frame)
        finally:
            camera.release()

    cv2.setNumThreads(3)
    patches()


def run_road_earlier():
    """Freeze the 330 s road geometry and compare vehicle images from a different time."""
    from road_base import np, pd, cv2, out, View, T, INK, BG, GOLD, images, text, titles, pixels, transform
    from road_base import cal, repo, strip_matrix, lanes
    from road_metrics import BOUNDARY_FRACTION
    from road_base import marked_tile
    from road_studies import box_sizes, image_edges, evaluate
    from elevation_video import motion

    def earlier():
        view = View()
        ref = next(images([cal["reference_frame"]]))[1]

        def reduced(raw):
            return cv2.resize(
                cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY),
                (1920, 1080),
                interpolation=cv2.INTER_AREA,
            )

        ref = reduced(ref)
        mask = np.full_like(ref, 255)
        bands = {}
        widths = {
            name: np.median(np.linalg.norm(a - b, axis=1)) for name, a, b in lanes()
        }
        arms = {}
        heading = (
            pd.read_csv(out / "headings.csv")
            .drop_duplicates("link")
            .set_index("link")
            .heading_deg
        )
        for a, xy in view.features:
            if a["role"] == "lane":
                bands[a["lane"]] = xy.astype("float32")
            if a["role"] == "estimated link":
                shape = pixels(np.diag([0.5, 0.5, 1.0]) @ np.linalg.inv(T), xy)
                cv2.fillPoly(mask, [shape], 0)
                # The painted strip is almost empty at 120 s. Test visible ends on
                # other carriageways too, without interpreting them as lane marks.
                key = a["link"]
                arms[key] = xy.astype("float32")
                axis = np.split(xy[:-1], 2)[0]
                angle = np.radians(heading.loc[key])
                if (axis[-1] - axis[0]) @ [np.sin(angle), np.cos(angle)] < 0:
                    axis = axis[::-1]
                view.lanes[key] = axis
        fixed = cv2.goodFeaturesToTrack(
            ref,
            maxCorners=2500,
            qualityLevel=0.01,
            minDistance=9,
            mask=cv2.erode(mask, np.ones((41, 41), np.uint8)),
        )
        d = pd.read_csv(repo / "artifacts/l3/pulse120/kinematics.csv")
        frames = sorted(d.source_frame.unique())
        chosen = [frames[int(len(frames) * p)] for p in (0.12, 0.5, 0.88)]
        strip = strip_matrix(16)[0]
        seen, tiles, rows, masks, centre_labels = set(), [], [], [], []
        for f, raw in images(chosen):
            current, n, err = motion(ref, reduced(raw), fixed)
            print(
                "Earlier frame",
                f,
                "static fit inliers",
                n,
                "median residual px",
                round(err, 3),
            )
            view.mats[f] = np.linalg.inv(current)
            local = T @ view.mats[f]
            plane = cv2.warpPerspective(raw, strip @ local, (1510, 240))
            cv2.rectangle(plane, (0, 216), (1510, 239), BG, -1)
            for x in range(50, 1510, 50):
                cv2.line(plane, (x, 208), (x, 220), INK, 1, 16)
            titles(
                plane,
                [text(15, 28, str(f), 21, INK, bold=True)]
                + [text(x, 229, str(x), 15, INK, "mm") for x in range(100, 1500, 100)],
            )
            masks.append(plane)
            a = d[
                d.source_frame.eq(f) & d.class_name.isin(["car", "van", "bus", "truck"])
            ].copy()
            a[["east", "north"]] = transform(local, a[["center_x", "center_y"]])
            a["piece"] = a.track_id
            a["lane"] = ""
            for lane, ring in {**arms, **bands}.items():
                inset = widths[lane] * BOUNDARY_FRACTION if lane in widths else 0
                a.loc[
                    [
                        cv2.pointPolygonTest(ring, (r.east, r.north), True) > inset
                        for r in a.itertuples()
                    ],
                    "lane",
                ] = lane
            a[["x", "y"]] = transform(strip, a[["east", "north"]])
            centre_labels.append(
                a[["source_frame", "track_id", "class_name", "x", "y", "lane"]].rename(
                    columns={"lane": "zone"}
                )
            )
            a = a[(a.lane != "") & ~a.track_id.isin(seen)]
            if not len(a):
                continue
            sizes = box_sizes(view, a)
            for r in a.merge(
                sizes,
                on=["source_frame", "track_id", "piece"],
                how="left",
                validate="1:1",
            ).itertuples():
                seen.add(r.track_id)
                rear, front = (
                    image_edges(view, raw, r)
                    if np.isfinite(r.chord)
                    else (np.nan, np.nan)
                )
                rows.append(
                    [f, r.track_id, r.chord, r.length, r.median_length, rear, front]
                )
                tile = np.full((180, 600, 3), BG, np.uint8)
                tile[:, 110:] = marked_tile(view, r, raw)
                titles(
                    tile,
                    [
                        text(10, 52, str(f), 21, INK),
                        text(10, 94, str(r.track_id), 20, GOLD),
                    ],
                )
                tiles.append(tile)
        for j in range(0, len(tiles), 14):
            page = tiles[j : j + 14]
            if len(page) % 2:
                page.append(np.full_like(page[0], BG))
            if not cv2.imwrite(
                str(out / f"earlier-ends-{j // 14}.jpg"),
                np.vstack([np.hstack(page[i : i + 2]) for i in range(0, len(page), 2)]),
            ):
                raise IOError("Missing earlier endpoint sheet")
        if not cv2.imwrite(str(out / "earlier-lanes.jpg"), np.vstack(masks)):
            raise IOError("Missing earlier strip sheet")
        pd.DataFrame(
            rows,
            columns="source_frame track_id chord length median_length rear front".split(),
        ).to_csv(out / "earlier-estimates.csv", index=False, float_format="%.6f")
        pd.concat(centre_labels).to_csv(
            out / "earlier-centres.csv", index=False, float_format="%.3f"
        )
        print("Earlier vehicle IDs:", len(rows))
        evaluate(pd.read_csv(out / "earlier-estimates.csv"), "earlier")

    cv2.setNumThreads(3)
    earlier()


def run_road_outline_video():
    """Close-up of a single slow group; original footage, no generated positions."""
    import sys
    from road_base import View, np, pd, cv2, text, titles, line, pixels, movie, images, out, INK, LIGHT, BG, GOLD, T
    from road_metrics import along

    W, H = 1280, 760
    BODY = (206, 242, 100)

    def guide(view, peak):
        line = view.lanes[peak.lane]
        centre = along(line, [(peak.rear_m + peak.front_m) / 2])[0]
        a = line[-1] - line[0]
        a = a / np.linalg.norm(a)
        p = np.eye(3)
        p[:2, :2] = np.array([a, [a[1], -a[0]]]) * W / (peak.visible_span_m + 11)
        p[:2, 2] = [W / 2, 241] - p[:2, :2] @ centre
        return p

    def draw(view, proj, row, sample, raw_frame, raw):
        panel = np.full((H, W, 3), BG, np.uint8)
        crop = cv2.warpPerspective(raw, proj @ T @ view.mats[raw_frame], (W, 450))
        arc = view.lanes[row.lane]
        g = (
            view.by_frame[sample]
            .set_index("track_id")
            .loc[list(map(int, row.ids.split()))]
        )
        pts = pixels(proj, g[["east", "north"]].to_numpy())
        x1, x2 = pts[[0, -1], 0]

        # Data update only on source observations, not on the intervening video frames.
        def bracket(lo, hi, y, colour):
            line(crop, np.int32([[lo, y], [hi, y]]), colour, 4)
            for x in (lo, hi):
                line(crop, np.int32([[x, y - 9], [x, y + 9]]), colour, 3)

        has_ends = row.status == "estimated"
        if has_ends:
            rear, front = pixels(proj, along(arc, [row.rear_m, row.front_m]))[:, 0]
            bracket(rear, front, 76, BODY)
            for i, x in [(0, rear), (-1, front)]:
                y = pts[i, 1]
                line(crop, np.int32([[x, 92], [x, y - 54]]), BODY, 1)
                line(crop, np.int32([[x, y - 45], [x, y + 45]]), BODY, 3)
        for x, y in pts:
            cv2.circle(crop, (x, y), 8, BG, -1, 16)
            cv2.circle(crop, (x, y), 5, GOLD, -1, 16)
        for x, y in pts[[0, -1]]:
            line(crop, np.int32([[x, y + 15], [x, 365]]), GOLD, 1)
        bracket(x1, x2, 383, GOLD)
        panel[78:528] = crop
        support = ""
        if g.speed_basis.eq("trailing").any():
            support = "   /   trailing speed"
        labels = [
            text(
                24,
                38,
                f"Slow group    /    {row.lane.title()} lane    /    {len(g)} vehicles{support}",
                27,
                INK,
                bold=True,
            ),
            text(W - 24, 38, f"0.5x replay    /    Sample {sample}", 22, LIGHT, "rm"),
            text(24, 577, "Vehicle centres", 23, GOLD, bold=True),
            text(246, 577, f"{row.centres_m:.1f} m", 31, GOLD, bold=True),
            text(475, 577, "Visible body span", 23, BODY, bold=True),
            text(
                727,
                577,
                f"{row.visible_span_m:.1f} m" if has_ends else "Uncertain",
                31,
                BODY,
                bold=True,
            ),
            text(W - 24, 577, f"Road fit: {view.scale['road']:.1f} m", 22, LIGHT, "rm"),
        ]
        cv2.line(panel, (24, 621), (W - 24, 621), (72, 68, 64), 1)
        labels.append(
            text(
                24,
                658,
                "Same vehicles at each height, without reapplying the speed threshold",
                21,
                LIGHT,
            )
        )
        for x, name in zip([24, 452, 894], ["relative", "road", "terrain"]):
            height = view.scale[name]
            length = row.visible_span_m * height / view.scale["road"]
            value = f"{length:.1f} m" if has_ends else "No estimate"
            labels.append(
                text(
                    x,
                    709,
                    f"{height:.1f} m height    /    {value}",
                    24,
                    BODY if name == "road" else INK,
                    bold=True,
                )
            )
        titles(panel, labels)
        return panel

    def render(preview):
        view = View()
        rows = pd.read_csv(out / "outlines.csv").query("model == 'road'")
        peak = rows.loc[rows.visible_span_m.idxmax()]
        proj = guide(view, peak)
        s = view.stride
        samples = np.arange(peak.source_frame - 10 * s, peak.source_frame + 4 * s, s)
        relevant = rows[rows.lane.eq(peak.lane) & rows.source_frame.isin(samples)]
        # Follow the group with the greatest overlap with the peak; never bridge a hole.
        reference = set(peak.ids.split())
        best = {}
        for f, g in relevant.groupby("source_frame"):
            scored = [(len(set(r.ids.split()) & reference), r) for r in g.itertuples()]
            score, chosen = max(scored, key=lambda x: x[0])
            if score:
                best[f] = chosen
        if len(best) != len(samples):
            raise ValueError("The focus group is not present throughout this window")
        frames = (
            [samples[2], peak.source_frame, samples[-1]]
            if preview
            else range(samples[0], samples[-1] + s)
        )
        enc = None if preview else movie(out / "visible-span.mp4", W, H, 2)
        try:
            for f, raw in images(frames):
                t = f - (f - samples[0]) % s
                panel = draw(view, proj, best[t], t, f, raw)
                if preview:
                    if not cv2.imwrite(str(out / f"visible-span-{t}.jpg"), panel):
                        raise IOError(t)
                else:
                    enc.stdin.write(panel.tobytes())
        finally:
            if enc:
                enc.stdin.close()
                if enc.wait() != 0:
                    raise IOError("Encoding failed")
        print(len(frames), "frames", len(samples), "observations")

    cv2.setNumThreads(3)
    render("--preview" in sys.argv)


def run_road_replay():
    """Geometry-only alternative L4 replay; preserve identities and avoid stale speed labels."""
    import json
    from mapview import tree, nodes
    from register import H, en, pair, l2
    from transfer import (
        np,
        pd,
        root,
        f,
        pose,
        road_h,
        altitude,
        map_pose,
        local_map,
        transform,
    )

    def expected_rows(k):
        ref = pd.read_csv(root.parent / "links.csv")[["frame", "id", "expected"]]
        merged = pd.read_csv(root.parent / "class-flow/merged.csv")
        aliases = {
            (r.source_frame, int(i)): r.track_id
            for r in merged.itertuples()
            for i in r.members.split()
        }
        ref["track_id"] = [aliases.get((r.frame, r.id), r.id) for r in ref.itertuples()]
        ref = ref.rename(columns={"frame": "source_frame"})
        out = ref.merge(
            k.reset_index(), on=["source_frame", "track_id"], validate="1:1"
        )
        assert len(out) == len(ref)
        return out

    def nearest(xy):
        # Raw OSM node order carries the direction on one-way roads. No heading filter.
        dist = {}
        for _, key, _ in pair:
            way = tree.find(f"way[@id='{key}']")
            assert way.find("tag[@k='oneway']").get("v") == "yes"
            line = np.array([nodes[n.get("ref")] for n in way.findall("nd")])
            v = np.diff(line, axis=0)
            assert np.all(np.linalg.norm(v, axis=1) > 0)
            distances = []
            for start in range(0, len(xy), 512):
                d = xy[start : start + 512, None, :] - line[:-1]
                t = np.clip((v * d).sum(2) / (v * v).sum(1), 0, 1)
                distances.append(np.linalg.norm(d - t[:, :, None] * v, axis=2).min(1))
            dist["E" if line[-1, 0] > line[0, 0] else "W"] = np.concatenate(distances)
        assert set(dist) == {"E", "W"}
        return np.where(dist["E"] < dist["W"], "E", "W")

    def export(k, xy, pixels, T, delta):
        ll = np.degrees(
            xy / l2.EARTH_RADIUS_M / [np.cos(np.radians(pose.latitude)), 1]
        ) + [pose.longitude, pose.latitude]
        ll = np.round(ll, 8)
        back = transform(np.linalg.inv(T), en(ll))
        assert np.linalg.norm(back - pixels, axis=1).max() < 0.1
        stride = int(k.groupby("path_id").source_frame.diff().mode().iloc[0])
        sections = (
            k.path_id.ne(k.path_id.shift()) | k.source_frame.diff().ne(stride)
        ).cumsum()
        features = []
        for _, g in k.groupby(sections):
            a = g.iloc[0]
            coords = ll[g.index].tolist()
            geom = (
                {"type": "Point", "coordinates": coords[0]}
                if len(g) == 1
                else {"type": "LineString", "coordinates": coords}
            )
            meta = {
                "track": int(a.track_id),
                "path": int(a.path_id),
                "first_frame": int(a.source_frame),
                "last_frame": int(g.source_frame.iloc[-1]),
                "stride": stride,
                "class": str(g.class_name.mode().iloc[0]),
            }
            features.append({"type": "Feature", "geometry": geom, "properties": meta})
        out = {
            "type": "FeatureCollection",
            "name": "Baner experimental road fit",
            "features": features,
            "calibration": {
                "f_px": f,
                "effective_height_m": road_h,
                "east_north_yaw": delta.tolist(),
                "pixel_to_local_en": T.tolist(),
                "origin_lonlat": [pose.longitude, pose.latitude],
                "reference_frame": int(pose.name),
                "status": "experimental, not surveyed",
            },
            "attribution": "Map fit: OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright",
        }
        (root / "road-fit.geojson").write_text(
            json.dumps(out, allow_nan=False, separators=(",", ":"))
        )
        print(
            "export",
            len(k),
            k.track_id.nunique(),
            k.path_id.nunique(),
            len(features),
            "pieces",
        )

    def run():
        k = (
            pd.read_csv(root.parent / "class-flow/tracks.csv")
            .sort_values(["path_id", "source_frame"])
            .reset_index(drop=True)
        )
        assert not k.duplicated(["source_frame", "track_id"]).any()
        ref = expected_rows(k)
        initial = en(k[["lon", "lat"]])
        pixels = transform(np.linalg.inv(H), initial)
        samples = k.state == "corridor"
        rows = []
        for name, h in [
            ("relative", pose.relative_altitude_m),
            ("terrain", altitude),
            ("joint_main", road_h),
        ]:
            for aligned in [False, True]:
                delta = map_pose(f, h) if aligned else np.zeros(3)
                T = local_map(f, h, delta)
                xy = transform(T, pixels)
                positions = nearest(xy)
                ok = ref.expected == positions[ref["index"]]
                agrees = positions[samples] == k.loc[samples, "direction"]
                rows.append(
                    [
                        name,
                        aligned,
                        ok.sum(),
                        len(ok),
                        ok.groupby(ref.id).all().sum(),
                        ref.id.nunique(),
                        agrees.sum(),
                        len(agrees),
                    ]
                )
                if name == "joint_main" and aligned:
                    export(k, xy, pixels, T, delta)
        report = pd.DataFrame(
            rows,
            columns="model aligned sample_ok samples all_ok_ids ids corridor_agree corridor_rows".split(),
        )
        print(report.to_string(index=False))
        report.to_csv(root / "road_replay.csv", index=False)

    run()


def run_road_review():
    """Revisit each assigned crossing against unaltered source crops, including the abstentions."""
    from collections import defaultdict
    from road_base import np, pd, cv2, out, View, T, TURNS, INK, BG, GOLD, DARK, images, transform, text, titles, pixels, line, W, DRAW_H as H

    def review(view):
        events = (
            pd.read_csv(out / "movements.csv")
            .query("model == 'road'")
            .sort_values(["status", "movement", "origin", "track_id"])
        )
        wanted = defaultdict(list)
        tiles = np.full((len(events), 154, 1460, 3), BG, np.uint8)
        for j, e in enumerate(events.itertuples()):
            g = view.tracks[
                view.tracks.path_id.eq(e.path_id)
                & view.tracks.source_frame.between(e.first_frame, e.last_frame)
            ]
            tile = tiles[j]
            status = "single" if e.min_heading_paths == 1 else e.status
            color = TURNS[e.movement] if status == "continuous" else GOLD
            titles(
                tile,
                [
                    text(12, 31, str(e.track_id), 22, INK, bold=True),
                    text(12, 66, e.movement, 20, color),
                    text(12, 101, status, 17),
                ],
            )
            for which, i in enumerate(
                np.rint(np.linspace(0, len(g) - 1, 6)).astype(int)
            ):
                a = g.iloc[i]
                wanted[a.source_frame].append((j, which, [a.east, a.north]))
            for _, part in g.groupby("piece"):
                p = pixels(view.map, part[["east", "north"]].to_numpy())
                p = np.int32(p * 0.29 + [1210, 8])
                line(tile, p, color, 2)
                cv2.circle(tile, p[-1], 4, color, -1, 16)
        planes = []
        samples = view.frames[2::8]
        for stamp, raw in images(set(wanted).union(samples)):
            if stamp in samples:
                hom = view.map @ T @ view.mats[stamp]
                planes.append(
                    cv2.warpPerspective(
                        cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), hom, (W, H)
                    )
                )
            proj = np.linalg.inv(T @ view.mats[stamp])
            for j, which, point in wanted[stamp]:
                x, y = pixels(proj, [point])[0]
                crop = raw[y - 110 : y + 110, x - 154 : x + 154]
                tile = cv2.resize(crop, (176, 126), interpolation=cv2.INTER_AREA)
                cv2.circle(tile, (88, 63), 4, DARK, 2, 16)
                cv2.circle(tile, (88, 63), 3, GOLD, 1, 16)
                offset = 122 + which * 180
                tiles[j, 4:130, offset : offset + 176] = tile
                titles(tiles[j], [text(offset + 88, 140, str(stamp), 14, INK, "mm")])
        pavement = np.percentile(planes, 35, axis=0).astype(np.uint8)
        if not cv2.imwrite(str(out / "crossing-base.png"), pavement):
            raise IOError("Map image")
        for i in range(0, len(events), 7):
            if not cv2.imwrite(
                str(out / f"crossings-{i // 7 + 1}.jpg"), np.vstack(tiles[i : i + 7])
            ):
                raise IOError("Contact sheet")

    cv2.setNumThreads(3)
    review(View())


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "road_audit": run_road_audit,
        "road_check_views": run_road_check_views,
        "road_earlier": run_road_earlier,
        "road_outline_video": run_road_outline_video,
        "road_replay": run_road_replay,
        "road_review": run_road_review,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
