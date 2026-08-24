"""Approach runs: run one study per process; see README for inputs."""


def run_approach_close():
    """Native-frame close-ups. Centre interpolation moves the crop, never a track observation."""
    from collections import defaultdict
    import sys
    from approach_views import (
        np,
        pd,
        cv2,
        base,
        FPS,
        S,
        T,
        stabilization,
        images,
        interp,
        save,
    )
    from approach_routes import load
    from approach_routes import border
    from approach_routes import BG, INK, SUBTLE, BAR, FILL, dashed
    from road_base import DARK, titles, text, movie

    WIDTH, HEIGHT = 1560, 912
    LEFT, TOP, STEP = 460, 84, 258
    PIC_W, PIC_H = 1080, 240
    NATIVE_W, NATIVE_H = 432, 96
    HALF = round(2 * FPS)

    def clips(k, ev, stride):
        result, shots = [], defaultdict(list)
        lines = border()
        for r in ev.itertuples():
            piece = k[k.piece.eq(r.piece)].sort_values("source_frame")
            f0 = (r.bracket_lo + r.bracket_hi) // 2
            times = np.arange(f0 - HALF, f0 + HALF)
            if (
                times.min() < piece.source_frame.min()
                or times.max() > piece.source_frame.max()
            ):
                raise ValueError("Insufficient continuous footage")
            idx = piece[piece.source_frame.eq(r.bracket_lo)].iloc[0]
            line = lines["paint" if r.basis == "paint" else (r.link, idx.map_part)]
            cam = np.interp(times, piece.source_frame, piece.x)
            mid = interp(line, cam)
            data = piece[piece.source_frame.between(times[0], times[-1])]
            if not data.source_frame.diff().dropna().eq(stride).all():
                raise ValueError("Gap inside crop")
            seq = data[
                data.map_part.eq(idx.map_part)
                & data.link.eq(r.link)
                & data.delta.notna()
            ]
            result.append((r, f0, seq))
            for t, cx, cy in zip(times, cam, mid):
                if not np.isfinite(cy):
                    cy = np.interp(cx, *line[np.argsort(line[:, 0])].T)
                shots[t].append((r.track_id, cx, cy, line))
        return result, shots

    def crop(raw, mat, cx, cy, boundary):
        x, y = cx - NATIVE_W / 2, cy - NATIVE_H / 2
        camera = np.array([[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]])
        im = cv2.warpPerspective(raw, camera @ S @ T @ mat, (NATIVE_W, NATIVE_H))
        points = np.arange(round(x), round(x) + NATIVE_W)
        edge = interp(boundary, points)
        valid = np.isfinite(edge)
        uv = (np.column_stack([points[valid], edge[valid]]) - [x, y]) * PIC_W / NATIVE_W
        return im, np.int32(np.rint(uv[::3]))

    def camera(im, line, paint):
        target = cv2.resize(im, (PIC_W, PIC_H), interpolation=cv2.INTER_CUBIC)
        overlay = target.copy()
        if len(line) > 1:
            if paint:
                cv2.polylines(overlay, [line], False, DARK, 4, 16)
                cv2.polylines(overlay, [line], False, INK, 2, 16)
            else:
                dashed(overlay, line, DARK, 11, 5)
                dashed(overlay, line, INK, 11, 2)
        cv2.addWeighted(overlay, 0.58, target, 0.42, 0, target)
        # The fixed notches identify the centre of the panning view, not y detections.
        xc = PIC_W // 2
        for y, sgn in [(0, 1), (PIC_H - 1, -1)]:
            p = np.int32([[xc - 11, y], [xc, y + sgn * 13], [xc + 11, y]])
            cv2.fillPoly(target, [p], DARK, lineType=16)
            cv2.fillPoly(target, [p + np.int32([0, -sgn * 4])], INK, lineType=16)
        return target

    def graph(img, seq, f0, at, y, r, labels, stride):
        x0, x1 = 123, 426
        cy = y + 145
        pos = lambda t: x0 + round((x1 - x0) * (t - f0 + HALF) / (2 * HALF - 1))
        east = r.link.endswith("-E")
        order = ["outer", "median"] if east else ["median", "outer"]
        for j, label in enumerate(order):
            labels.append(
                text(25, cy - 39 + j * 78, label.capitalize(), 17, FILL[label])
            )
        cv2.line(img, (x0, cy), (x1, cy), (127, 139, 143), 1, 16)
        labels.append(text(25, cy, "Split", 16, SUBTLE))
        cv2.line(img, (pos(at), cy - 59), (pos(at), cy + 59), SUBTLE, 1, 16)
        prev = None
        stamp = None
        for p in seq.itertuples():
            q = (
                pos(p.source_frame),
                cy + round((-1 if east else 1) * np.clip(p.delta, -0.4, 0.4) * 145),
            )
            if prev is not None and p.source_frame == stamp + stride:
                cv2.line(
                    img, prev, q, INK if p.source_frame <= at else (94, 104, 107), 2, 16
                )
            shade = FILL[p.where] if p.source_frame <= at else (136, 144, 147)
            cv2.circle(img, q, 4 if p.source_frame <= at else 2, shade, -1, 16)
            prev, stamp = q, p.source_frame
        labels.extend(
            [
                text(x0, cy + 74, "-2 s", 15, SUBTLE),
                text(x1, cy + 74, "+2 s", 15, SUBTLE, "rm"),
                text((x0 + x1) // 2, cy + 74, "Crossing", 15, SUBTLE, "mm"),
            ]
        )

    def sheet(series, buffer, start, page, pages, flags, stride):
        paint = series[0][0].basis.startswith("paint")
        topic = "Painted line" if paint else "Inferred stream split"
        desc = "Northwest inbound" if paint else "Northwest outbound"
        img = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        labels = [
            text(24, 39, topic, 30, INK, bold=True),
            text(LEFT, 40, desc, 23, SUBTLE),
            text(
                WIDTH - 24,
                39,
                f"{start / FPS:+.1f} s      /      Half speed      /      {page} of {pages}",
                22,
                INK,
                "rm",
            ),
        ]
        for j, (event, mid, seq) in enumerate(series):
            y = TOP + STEP * j
            frame = mid + start
            idx = event.track_id
            pic, edge = buffer[idx, frame]
            img[y : y + PIC_H, LEFT : LEFT + PIC_W] = camera(pic, edge, paint)
            labels.extend(
                [
                    text(24, y + 22, f"ID  {idx}", 25, INK, bold=True),
                    text(425, y + 22, f"Frame {frame}", 17, SUBTLE, "rm"),
                    text(
                        24,
                        y + 58,
                        f"{event.before.capitalize()}   \u2192   {event.after.capitalize()}",
                        21,
                        FILL[event.after],
                        bold=True,
                    ),
                ]
            )
            if idx in flags:
                labels.append(text(425, y + 58, flags[idx], 16, SUBTLE, "rm"))
            graph(img, seq, mid, frame, y, event, labels, stride)
            cv2.line(img, (20, y - 9), (WIDTH - 20, y - 9), BAR, 1)
        cv2.line(img, (20, HEIGHT - 53), (WIDTH - 20, HEIGHT - 53), BAR, 1)
        labels.extend(
            [
                text(
                    24,
                    HEIGHT - 27,
                    "Observed centres at 5 Hz     /     Video at half speed",
                    19,
                    SUBTLE,
                ),
                text(
                    WIDTH - 23,
                    HEIGHT - 27,
                    "Paint crossing does not prove full clearance"
                    if paint
                    else "Traffic streams are not marked lanes",
                    19,
                    INK,
                    "rm",
                ),
            ]
        )
        titles(img, labels)
        return img

    def render(preview):
        k, stride = load()
        events = pd.read_csv(base / "changes.csv")
        events = events[events.status.eq("sustained")].sort_values(
            ["basis", "bracket_lo"]
        )
        checks = pd.read_csv(base / "silhouettes.csv")
        flags = {
            i: "Straddles line"
            for i, g in checks.groupby("track_id")
            if g.straddles.all()
        }
        groups = []
        for kind, ev in events.groupby(
            events.basis.str.startswith("paint"), sort=False
        ):
            for first in range(0, len(ev), 3):
                groups.append(ev.iloc[first : first + 3])
        steps = [-50, 0, 47] if preview else range(-HALF, HALF)
        mats = stabilization()
        target = None if preview else movie(base / "trajectories.mp4", WIDTH, HEIGHT, 2)
        try:
            for page, events in enumerate(groups, 1):
                series, shots = clips(k, events, stride)
                buffer = {}
                stamps = {mid + s for _, mid, _ in series for s in steps}
                for f, raw in images(stamps):
                    for idx, cx, cy, edge in shots[f]:
                        buffer[idx, f] = crop(raw, mats[f], cx, cy, edge)
                for t in steps:
                    picture = sheet(series, buffer, t, page, len(groups), flags, stride)
                    if preview:
                        save(base / f"turn-{page}-{t}.jpg", picture)
                    else:
                        target.stdin.write(picture.tobytes())
                print("Group", page, "frames", len(steps), flush=True)
        finally:
            if target:
                target.stdin.close()
                if target.wait():
                    raise IOError("Trajectory encoding failed")

    cv2.setNumThreads(2)
    render("--preview" in sys.argv)


def run_approach_evidence():
    """Independent image marks and per-ID lateral votes. Does not alter any labels."""
    from pathlib import Path
    from approach_views import np, pd, base, interp, PPM
    from approach_routes import load, intervals
    from approach_rules import faces, sample, BAND_GUARD
    from approach_routes import border

    def silhouettes(k):
        p = pd.read_csv(Path(__file__).with_name("approach_silhouettes.csv"))
        ev = pd.read_csv(base / "changes.csv")
        b = border()
        rows = []
        for r in p.itertuples():
            match = ev[
                ev.track_id.eq(r.track_id)
                & ev.start.le(r.frame)
                & ev.finish.ge(r.frame)
            ]
            if len(match) != 1 or r.frame in k.source_frame.values:
                raise ValueError("Need a between-sample frame from the same episode")
            e = match.iloc[0]
            q = k[k.piece.eq(e.piece) & k.source_frame.between(e.start, e.finish)]
            ref = b["paint" if e.basis == "paint" else (e.link, q.map_part.iloc[0])]
            y = float(interp(ref, r.x))
            if not np.isfinite(y) or r.upper >= r.lower:
                raise ValueError("Invalid extent")
            before = r.frame < e.depart
            if not before and r.frame <= e.arrive:
                raise ValueError("Not a stable endpoint sample")
            label = e.before if before else e.after
            above = (q.direction.iloc[0] == "E") == (label == "outer")
            margin = y - r.lower if above else r.upper - y
            rows.append(
                [
                    r.track_id,
                    r.frame,
                    "before" if before else "after",
                    label,
                    y,
                    r.upper,
                    r.lower,
                    margin,
                    r.upper < y < r.lower,
                    r.note,
                ]
            )
        results = pd.DataFrame(
            rows,
            columns=(
                "track_id frame phase expected stripe_y upper lower "
                "clearance_px straddles note"
            ).split(),
        )
        results.to_csv(base / "silhouettes.csv", index=False, float_format="%.3f")
        print(
            results.groupby(["track_id", "phase"])
            .agg(
                closest=("clearance_px", "min"),
                furthest=("clearance_px", "max"),
                overlap=("straddles", "sum"),
            )
            .round(1)
        )

    def vote(k, stride, clip):
        # Look for support on different time intervals using one median per larger
        # tracked body. Neither the painted labels nor the predicted sides are inputs.
        k = k[k.class_name.isin(["car", "van", "bus", "truck"])].copy()
        if "piece" not in k:
            k["piece"] = k.track_id
        mode = pd.read_csv(base / "modes.csv").set_index("link")
        k = k.sort_values(["piece", "source_frame"])
        rows = []
        for name, part, face in faces():
            g = k[k.link.eq(name)].copy()
            g["r"] = sample(g, face)
            width = np.median(np.abs(face.edge_y - face.median_y))
            sign = 1 if name.endswith("-E") else -1
            split = mode.loc[name, "split"]
            for q in intervals(g[g.r.between(0.05, 0.95)], stride, []):
                advance = (q.x.iloc[-1] - q.x.iloc[0]) * sign
                if advance < width * 1.5 or len(q) < 4:
                    continue
                r = q.r.median()
                band = (
                    "centre"
                    if abs(r - split) <= BAND_GUARD
                    else ("median" if r < split else "outer")
                )
                rows.append(
                    [
                        clip,
                        name,
                        q.track_id.iloc[0],
                        q.source_frame.iloc[0],
                        q.source_frame.iloc[-1],
                        advance / PPM,
                        r,
                        band,
                    ]
                )
        d = pd.DataFrame(
            rows,
            columns="clip link track_id first last advance_m fraction position".split(),
        )
        return d.sort_values("advance_m", ascending=False).drop_duplicates(
            ["link", "track_id"]
        )

    def main():
        k, stride = load()
        silhouettes(k)
        earlier = pd.read_csv(base / "earlier-riders.csv")
        votes = pd.concat(
            [vote(k, stride, "replay"), vote(earlier, stride, "earlier")],
            ignore_index=True,
        )
        print(pd.crosstab([votes["clip"], votes.link], votes.position))
        votes.to_csv(base / "held-tracks.csv", index=False, float_format="%.5f")
        marks = pd.read_csv(base / "verify-marks.csv")
        q = marks.pivot(index="track_id", columns="col", values="offset_px")
        s = pd.read_csv(base / "verify-flows.csv").set_index("track_id")
        if not q.index.equals(s.sort_index().index):
            raise ValueError("Mismatch between image and flow audits")
        if not ((q[0] * s.before_px > 0) & (q[2] * s.after_px > 0)).all():
            raise ValueError("Endpoint contradicts observation")
        print(
            "Image check",
            len(q),
            "transitions, maximum central distance",
            q[1].abs().max(),
        )
        print(
            "Supported flow",
            s.supported.sum(),
            "of",
            s.steps.sum(),
            "with patches",
            s.matched.sum(),
        )

    main()


def run_approach_occupancy():
    """Sample cross-sectional occupancy outside the two evaluation intervals, not new IDs."""
    import csv
    import os
    from pathlib import Path
    import sys

    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import cv2
    import torch

    here = Path(__file__).resolve()
    repo = here.parents[3]
    base = here.parents[1] / "approach-flow"
    sys.path.insert(0, str(repo))
    from video_intelligence.l1 import RoadUserDetector

    def sweep():
        weight = repo / ".experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt"
        if not weight.is_file():
            raise FileNotFoundError(weight)
        target = base / "occupancy.csv"
        if target.exists():
            raise FileExistsError(target)
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        device = "0" if torch.cuda.is_available() else "cpu"
        print("Sampling on", device, flush=True)
        det = RoadUserDetector(
            "geotrax", str(weight), device, 1280, 0.30, 0.45, 250, False
        )
        rows = []
        for i, file in enumerate(
            sorted((base / "observations").glob("*.jpg"), key=lambda a: int(a.stem))
        ):
            im = cv2.imread(str(file))
            if im is None:
                raise IOError(file)
            d = det.detect(im, "tiled", 1280, 0.2, "ownership", [])
            for box, score, kind in zip(d.boxes, d.scores, d.classes):
                l, t, r, b = map(float, box)
                rows.append(
                    (
                        int(file.stem),
                        det.names[kind],
                        score,
                        (l + r) / 2,
                        (t + b) / 2,
                        r - l,
                        b - t,
                    )
                )
            if i % 25 == 0:
                print(i + 1, file.stem, len(rows), flush=True)
        if not rows:
            raise ValueError("No observations")
        with target.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow("source_frame kind confidence x y length width".split())
            w.writerows(rows)
        print("Vehicle detections (not distinct vehicles):", len(rows))

    sweep()


def run_approach_transfer_video():
    """Display the two time-transfer checks with their scored observation denominators."""
    import sys
    from approach_views import np, pd, cv2, images, base, W, H, S, T, FPS, save
    from approach_routes import BG, INK, BAR, SUBTLE, TEAL, AMBER, point, dashed
    from approach_routes import symbol, SHORT, SIDE
    from approach_transfer import HERE, schedule, INDICES, STRIDE
    from approach_routes import border
    from road_base import text, titles, movie

    WIDTH, HEIGHT = 1600, 1000

    def bounds():
        paint = set(pd.read_csv(base / "cap.csv").link)
        for key, points in border().items():
            if key == "paint" or key[0] not in paint:
                yield np.int32(np.rint(points)), key == "paint"
        for _, p in pd.read_csv(base / "cap.csv").groupby(["link", "part"]):
            yield np.int32(np.rint(p[["x", "split"]].values)), True

    def chart(im, labels, report):
        x0, x1 = 977, 1566
        labels.extend(
            [
                text(x0, 563, "Clear visual checks", 26, INK, bold=True),
                text(x1, 563, "3 frames in this clip", 18, SUBTLE, "rm"),
            ]
        )
        for j, (key, caption) in enumerate(
            [
                ("baseline", "Original tracks"),
                ("riders", "With rider tracking"),
                ("support", "With extra motion evidence"),
            ]
        ):
            s = report[report.method.eq(key)].sum(numeric_only=True)
            y = 621 + 86 * j
            labels.extend(
                [
                    text(x0, y, caption, 21, INK),
                    text(x1, y, f"{s.agree} / {s.clear}", 21, INK, "rm", True),
                ]
            )
            cv2.rectangle(im, (x0, y + 24), (x1, y + 33), BAR, -1)
            a = x0 + round((x1 - x0) * s.agree / s.clear)
            cv2.rectangle(im, (x0, y + 24), (a, y + 33), TEAL, -1)
        labels.extend(
            [
                text(x0, 876, f"{s.agree} agree", 20, TEAL, bold=True),
                text(x0 + 185, 876, f"{s.withheld} withheld", 20, INK),
                text(x1, 876, f"{s.missing} missing", 20, INK, "rm"),
                text(x0, 920, "Same camera and road map for each method", 18, SUBTLE),
            ]
        )

    def shot(img, mat, f, g, curves, report, progress):
        plane = cv2.warpPerspective(img, S @ T @ mat, (W, H))
        over = plane.copy()
        for curve, solid in curves:
            if solid:
                cv2.polylines(over, [curve], False, INK, 2, 16)
            else:
                dashed(over, curve, INK, 10, 1)
        cv2.addWeighted(over, 0.65, plane, 0.35, 0, plane)
        for r in g.itertuples():
            mark = (
                SHORT
                if r.track_id >= 20000
                else (SIDE if r.fringe == "outer" else "primary")
            )
            symbol(plane, (round(r.x), round(r.y)), mark, r.side)
        frame = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        frame[114:464] = plane[32:382, :WIDTH]
        frame[568:925, :938] = plane[34:391, W - 938 :]
        for y in (69, 511, 958):
            cv2.line(frame, (0, y), (WIDTH, y), BAR, 1)
        labels = [
            text(23, 34, "Baner Road", 30, INK, bold=True),
            text(224, 35, "Time transfer", 22, SUBTLE),
            text(605, 35, "Median side", 21, TEAL),
            text(823, 35, "Outer side", 21, AMBER),
            text(1028, 35, "Unassigned", 21, INK),
            text(
                1577, 35, f"{f / FPS:05.1f} s     /     Frame {f}", 22, INK, "rm", True
            ),
            text(23, 92, "NW inbound   \u2192", 21, INK, bold=True),
            text(245, 92, "Painted split", 20, SUBTLE),
            text(23, 487, "NW outbound   \u2190", 21, INK, bold=True),
            text(245, 487, "Inferred streams", 20, SUBTLE),
            text(23, 540, "SE outbound   \u2192", 21, INK, bold=True),
            text(245, 540, "Side only", 20, SUBTLE),
            text(23, 939, "SE inbound   \u2190", 21, INK, bold=True),
            text(245, 939, "Side only", 20, SUBTLE),
            text(
                23,
                977,
                "Square: separate short track     /     Ring: outer-edge evidence",
                18,
                SUBTLE,
            ),
            text(
                1577,
                977,
                "Observed centres     /     5 samples per second",
                18,
                SUBTLE,
                "rm",
            ),
        ]
        for x, side in [(584, "median"), (802, "outer"), (1007, "")]:
            point(frame, (x, 35), side, 2)
        chart(frame, labels, report)
        titles(frame, labels)
        cv2.line(frame, (0, HEIGHT - 3), (round(progress * WIDTH), HEIGHT - 3), TEAL, 4)
        return frame

    def run(preview):
        mats = {
            int(a[0]): a[3:].reshape(3, 3)
            for a in pd.read_csv(HERE / "alignment.csv").to_numpy()
        }
        checks = pd.read_csv(HERE / "scores.csv")
        curves = list(bounds())
        target = (
            None
            if preview
            else movie(base / "time-transfer.mp4", WIDTH, HEIGHT, STRIDE)
        )
        try:
            for sec, seq in schedule().items():
                table = pd.read_csv(HERE / f"{sec}-support.csv")
                samples = table[table.link.notna()].fillna({"side": "", "fringe": ""})
                scores = checks[checks["clip"].eq(sec)]
                frames = [seq[i] for i in INDICES] if preview else seq
                for f, im in images(frames):
                    g = samples[samples.source_frame.eq(f)]
                    frame = shot(
                        im, mats[f], f, g, curves, scores, (seq.index(f) + 1) / len(seq)
                    )
                    if preview:
                        save(HERE / f"review-{f}.jpg", frame)
                    else:
                        target.stdin.write(frame.tobytes())
        finally:
            if target:
                target.stdin.close()
                if target.wait():
                    raise IOError("Transfer video encoding failed")

    cv2.setNumThreads(2)
    run("--preview" in sys.argv)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "approach_close": run_approach_close,
        "approach_evidence": run_approach_evidence,
        "approach_occupancy": run_approach_occupancy,
        "approach_transfer_video": run_approach_transfer_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
