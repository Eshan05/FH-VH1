"""Flow runs: run one study per process; see README for inputs."""


def run_divider_video():
    from divider import P, check, cv2, df, fit, np, repo, root, shift, subprocess, ways

    def label(a, s, x, y, c=(248, 248, 248), size=0.72):
        cv2.putText(a, s, (x, y), 0, size, (18, 18, 18), 4, 16)
        cv2.putText(a, s, (x, y), 0, size, c, 2, 16)

    def pix(p):
        return tuple(np.rint((p - [-105, 19]) * [6.1, -6.1]).astype(int))

    colors = {"W": (51, 183, 255), "E": (213, 229, 47)}
    training = (247, 215, 119)
    test = (243, 135, 251)
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cap.set(1, 9890)
    ff = subprocess.Popen(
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
            "1600x984",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "divider.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f in range(9890, 10035, 6):
            if f != 9890:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            a = np.full((984, 1600, 3), 23, np.uint8)
            a[:450, :800] = cv2.resize(im, (800, 450), interpolation=cv2.INTER_AREA)
            label(
                a,
                "BANER ROAD    /    " + str(round(f * 1001 / 30000, 1)) + " s",
                840,
                62,
                size=1,
            )
            label(a, "Fit divider", 840, 122, training, 0.9)
            label(a, "Held-out divider", 1120, 122, test, 0.9)
            label(a, "Median held-out offset from map midpoint", 840, 196, size=0.89)
            label(a, "7.02 m   to   3.89 m", 840, 261, size=1.25)
            label(a, "Vehicle rings: observed travel direction", 840, 339)
            label(a, "Eastbound", 840, 397, colors["E"], 0.86)
            label(a, "Westbound", 1080, 397, colors["W"], 0.86)
            for i, pt in enumerate(fit + check):
                cv2.circle(
                    a,
                    tuple(np.rint(np.array(pt) / 1.8).astype(int)),
                    5,
                    training if i < len(fit) else test,
                    -1,
                    16,
                )
            for r in df[df.frame == f].itertuples():
                cv2.circle(
                    a,
                    (round(r.x / 4.8), round(r.y / 4.8)),
                    11,
                    colors[r.expected],
                    2,
                    16,
                )
            for idx, delta in enumerate([np.zeros(2), shift]):
                panel = a[508:918, idx * 800 + 3 : idx * 800 + 797]
                panel[:] = (39, 34, 31)
                label(
                    a,
                    ["L2 projection", "Divider correction"][idx],
                    idx * 800 + 23,
                    491,
                    size=0.94,
                )
                for k, line in ways.items():
                    pts = np.array([pix(p) for p in line])
                    cv2.polylines(panel, [pts], False, (77, 70, 66), 32, 16)
                    cv2.polylines(panel, [pts], False, colors[k], 2, 16)
                for i, p in enumerate(P):
                    cv2.circle(
                        panel,
                        pix(p + delta),
                        5,
                        training if i < len(fit) else test,
                        -1,
                        16,
                    )
                for r in df[df.frame == f].itertuples():
                    pt = pix([r.e, r.n] + delta)
                    cv2.circle(panel, pt, 9, (12, 12, 12), 5, 16)
                    cv2.circle(panel, pt, 9, colors[r.expected], 3, 16)
                    if r.id in (121, 18, 80):
                        label(panel, str(r.id), pt[0] - 12, pt[1] - 15, size=0.59)
                label(panel, "10 m", 24, 363)
                cv2.line(panel, (24, 378), (85, 378), (250, 250, 250), 3)
            label(
                a,
                "North up   /   Unsnapped positions   /   No lane assignments",
                20,
                962,
            )
            label(
                a,
                "Map data (c) OpenStreetMap contributors   /   ODbL",
                950,
                962,
                size=0.68,
            )
            ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_flow_video():
    from discover import (
        cv2,
        divider,
        edges,
        features,
        ground,
        k,
        line,
        lines,
        mat,
        np,
        out,
        partials,
        paths,
        queues,
        repo,
        riders,
        segment,
    )
    import subprocess

    ink = (28, 23, 20)
    white = (244, 244, 244)
    teal = (202, 222, 45)
    gold = (54, 189, 250)
    rose = (149, 83, 255)
    lilac = (255, 162, 198)

    def label(a, t, x, y, c=white, size=0.75):
        cv2.putText(a, t, (x, y), 0, size, c, 2, 16)

    def north(xy):
        return np.rint((ground(xy) - [-111, 30]) * [4.3, -4.3] + [12, 8]).astype(
            np.int32
        )

    def paint(a, project):
        layer = a.copy()
        for feat in features[:4]:
            l = feat["properties"]["link"]
            v = edges[l[-1]]
            lo, hi = (-750, -155) if l.startswith("SE") else (155, 800)
            pts = project(np.vstack([segment(lo, hi, divider), segment(hi, lo, v)]))
            color = teal if l.endswith("E") else gold
            cv2.fillPoly(layer, [pts], color)
            cv2.polylines(a, [pts], True, color, 2, 16)
        cv2.addWeighted(layer, 0.13, a, 0.87, 0, a)
        layer = a.copy()
        for route, i, xy in paths + partials:
            pts = project(xy)
            c = (
                white
                if route.startswith("junction")
                else lilac
                if "south" in route
                else (175, 160, 131)
            )
            cv2.polylines(layer, [pts], False, ink, 4, 16)
            cv2.polylines(layer, [pts], False, c, 2, 16)
        cv2.addWeighted(layer, 0.57, a, 0.43, 0, a)
        for l in lines:
            cv2.polylines(a, [project(l)], False, white, 2, 16)
        cv2.polylines(a, [project(line)], False, teal, 3, 16)

    base = np.full((420, 600, 3), (40, 34, 29), np.uint8)
    paint(base, north)
    label(base, "N", 544, 40)
    cv2.arrowedLine(base, (552, 92), (552, 52), white, 2, 16, tipLength=0.3)
    label(base, "10 m", 20, 376)
    cv2.line(base, (20, 388), (63, 388), white, 3)

    def stroke(a, p):
        cv2.polylines(a, [p], False, ink, 10, 16)
        cv2.polylines(a, [p], False, rose, 6, 16)
        for v in [p[0], p[-1]]:
            cv2.circle(a, v, 7, rose, -1, 16)

    def render(f, im):
        a = np.full((972, 2040, 3), ink, np.uint8)
        view = a[80:890, :1440]
        view[:] = cv2.resize(im, (1440, 810), interpolation=cv2.INTER_AREA)
        inv = np.linalg.inv(mat[f])

        def screen(xy):
            return np.rint(
                cv2.perspectiveTransform(
                    np.asarray(xy, dtype=float)[None] / 0.375, inv
                )[0]
                * 0.375
            ).astype(np.int32)

        paint(view, screen)
        panel = a[80:500, 1440:]
        panel[:] = base
        sub = k[k.source_frame == f]
        active = sub[(sub.link != "") | (sub.state == "junction")]
        for r in active.itertuples():
            c = teal if r.direction == "E" else gold if r.direction == "W" else lilac
            p = round(r.center_x * 0.375), round(r.center_y * 0.375)
            q = tuple(
                np.rint(
                    (np.array([r.east, r.north]) - [-111, 30]) * [4.3, -4.3] + [12, 8]
                ).astype(int)
            )
            for img, pt in [(panel, q), (view, p)]:
                cv2.circle(img, pt, 5, ink, -1, 16)
                cv2.circle(img, pt, 3, c, -1, 16)
            if riders and r.class_name == "motorcycle":
                cv2.circle(view, p, 9, c, 2, 16)
            if r.track_id in [121, 64, 19, 154, 214, 196] and r.route:
                past = k[
                    (k.part == r.part)
                    & (k.source_frame <= f)
                    & (k.source_frame > f - 120)
                ]
                if len(past) > 2:
                    cv2.polylines(
                        view, [screen(past[["x", "y"]].to_numpy())], False, lilac, 4, 16
                    )
                    cv2.polylines(
                        panel, [north(past[["x", "y"]].to_numpy())], False, lilac, 3, 16
                    )
                cv2.circle(view, p, 17, lilac, 3, 16)
                cv2.rectangle(
                    view, (p[0] - 22, p[1] - 42), (p[0] + 22, p[1] - 19), ink, -1
                )
                label(view, str(r.track_id), p[0] - 18, p[1] - 24, lilac, 0.56)
        current = [q for q in queues if q[0] == f]
        for _, l, ids, z, xy in current:
            stroke(view, screen(xy))
            stroke(panel, north(xy))
            for r in sub[sub.track_id.isin(ids)].itertuples():
                cv2.circle(
                    view,
                    (round(r.center_x * 0.375), round(r.center_y * 0.375)),
                    14,
                    rose,
                    3,
                    16,
                )
        label(
            a,
            "BANER ROAD    /    MOTORCYCLES RINGED"
            if riders
            else "BANER ROAD    /    MOVEMENT NETWORK",
            28,
            53,
            white,
            1.02,
        )
        label(a, f"{f * 1001 / 30000:.1f} s    /    {f}", 1100, 52)
        label(a, "SRT projection   /   North up", 1470, 52, white, 0.9)
        turns = sum(("south" in v) != ("north" in v) for v, i, p in paths)
        label(a, "OBSERVED PATHS    /    30 s", 1470, 543)
        label(
            a,
            f"{len(paths) - turns} through     {turns} turns     {len(partials)} partial",
            1470,
            590,
            lilac,
            0.87,
        )
        label(a, "EASTBOUND    /    MARKED SECTION", 1470, 660)
        for j, l in enumerate(["median", "outer"]):
            sel = sub[sub.lane == l]
            label(a, l.title(), 1470, 701 + 40 * j, teal)
            label(a, f"{len(sel)} tracks", 1625, 701 + 40 * j)
            label(
                a,
                f"{sel.speed_kmh.median():.1f} km/h"
                if sel.speed_kmh.notna().any()
                else "n/a",
                1820,
                701 + 40 * j,
            )
        label(a, "LONGEST SLOW GROUP   /   CENTRE SPAN", 1470, 806, white, 0.69)
        if current:
            _, l, ids, z, xy = max(current, key=lambda q: q[3])
            label(
                a,
                f"{l.title()}    {len(ids)} tracks    {z:.1f} m",
                1470,
                859,
                rose,
                0.92,
            )
        else:
            label(a, "No qualifying group", 1470, 859, white, 0.85)
        label(a, "Eastbound", 28, 940, teal)
        label(a, "Westbound", 212, 940, gold)
        label(a, "Turns / junction", 405, 940, lilac)
        label(a, "Slow group", 655, 940, rose)
        label(
            a,
            "Speed excludes motorcycles   /   Slow groups are not queues"
            if riders
            else "Estimated geometry   /   Slow groups are not confirmed queues",
            950,
            940,
            white,
            0.76,
        )
        return a

    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    ff = subprocess.Popen(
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
            "2040x972",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "network.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in (10190, 10520):
            cap.set(1, start)
            for f in range(start, start + 150, 6):
                if f != start:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                ff.stdin.write(render(f, im).tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_gate_review():
    import cv2, numpy as np
    from pathlib import Path

    root = Path(__file__).resolve().parent
    cap = cv2.VideoCapture(
        str(root.parents[1] / "artifacts/originals/Intersection_Merged.MP4")
    )
    cap.set(1, 9890)
    rows = []
    for j in range(6):
        row = []
        for i in range(25):
            if i or j:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            row.append(
                cv2.resize(im[1400:, 610:770], (56, 266), interpolation=cv2.INTER_AREA)
            )
        rows.append(np.hstack(row))
    cap.release()
    cv2.imwrite("gate-all.jpg", np.vstack(rows))


def run_link_check():
    """Offline diagnostic: known Baner through traffic, not junction turns."""
    import csv, subprocess
    from pathlib import Path
    import xml.etree.ElementTree as ET
    import cv2
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    frames = range(9890, 10035, 6)
    # Visual directions on reference.jpg: upper right = west, lower left = east.
    truth = {121: "W", 18: "W", 14: "W", 25: "E", 80: "E", 12: "E", 67: "E", 72: "E"}
    ids = {"E": "239844585", "W": "250162145", "side": "103404832"}
    data = pd.read_csv(repo / "artifacts/l3/approach30/kinematics.csv")
    data = data[
        data.source_frame.isin(frames)
        & data.track_id.isin(truth)
        & data.kinematics_valid
    ]
    lat, lon = data[["local_origin_latitude", "local_origin_longitude"]].iloc[0]
    tree = ET.parse(root / "baner.osm")
    nodes = {
        n.get("id"): np.radians([float(n.get("lon")) - lon, float(n.get("lat")) - lat])
        * 6378137
        * [np.cos(np.radians(lat)), 1]
        for n in tree.findall("node")
    }
    ways = {
        k: np.array(
            [nodes[x.get("ref")] for x in tree.find(f"way[@id='{v}']").findall("nd")]
        )
        for k, v in ids.items()
    }

    def closest(pt, line):
        v = np.diff(line, axis=0)
        t = np.clip(((pt - line[:-1]) * v).sum(axis=1) / (v * v).sum(axis=1), 0, 1)
        q = line[:-1] + t[:, None] * v
        dist = np.linalg.norm(q - pt, axis=1)
        i = dist.argmin()
        return dist[i], q[i], v[i] / np.linalg.norm(v[i])

    records = []
    for i, g in data.groupby("track_id"):
        g = g.sort_values("source_frame")
        pos = g[["ground_east_m", "ground_north_m"]].to_numpy()
        for r, p in zip(g.itertuples(), pos):
            local = pos[abs(g.source_frame.to_numpy() - r.source_frame) <= 30]
            d = local[-1] - local[0]
            cand = {k: closest(p, ways[k]) for k in ["E", "W"]}
            near = min(cand, key=lambda k: cand[k][0])
            ok = [
                k
                for k, (dist, q, v) in cand.items()
                if dist <= 12
                and np.linalg.norm(d) >= 1
                and d @ v >= 0.707107 * np.linalg.norm(d)
            ]
            link = ok[0] if len(ok) == 1 else "?"
            dist, q, _ = cand[link] if link != "?" else (np.nan, [np.nan, np.nan], None)
            records.append(
                dict(
                    frame=r.source_frame,
                    id=i,
                    expected=truth[i],
                    nearest=near,
                    chosen=link,
                    osm_way=ids.get(link, ""),
                    offset_m=dist,
                    e=p[0],
                    n=p[1],
                    snap_e=q[0],
                    snap_n=q[1],
                    x=r.center_x,
                    y=r.center_y,
                )
            )
    df = pd.DataFrame(records)
    df.to_csv(root / "links.csv", index=False)
    for i, g in df.groupby("id"):
        print(
            i,
            len(g),
            truth[i],
            sum(g.nearest == truth[i]),
            sum(g.chosen == truth[i]),
            sum(g.chosen == "?"),
            round(g.offset_m.median(), 2),
        )
    print(
        "total",
        len(df),
        sum(df.nearest == df.expected),
        sum(df.chosen == df.expected),
        sum(df.chosen == "?"),
    )
    colors = {"E": (212, 222, 57), "W": (61, 175, 255), "?": (205, 205, 205)}

    def txt(im, s, x, y, c=(244, 244, 244), sz=0.72):
        cv2.putText(im, s, (x, y), 0, sz, (18, 18, 18), 4, 16)
        cv2.putText(im, s, (x, y), 0, sz, c, 2, 16)

    def pt(e, n):
        return (round((e + 99) * 5.6), round((23 - n) * 5.6))

    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cap.set(1, frames.start)
    ff = subprocess.Popen(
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
            "1680x720",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "links.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f in frames:
            if f != frames.start:
                for _ in range(5):
                    assert cap.grab()
            ok, src = cap.read()
            assert ok
            a = np.full((720, 1680, 3), 23, np.uint8)
            left = a[80:620, :960]
            left[:] = cv2.resize(src, (960, 540), interpolation=cv2.INTER_AREA)
            right = a[80:620, 968:]
            right[:] = (37, 33, 30)
            txt(
                a,
                f"Intersection   /   {f * 1001 / 30000:.1f} s    /    8 selected vehicles",
                22,
                49,
                sz=0.91,
            )
            txt(a, "Baner Road    /    North up", 992, 49, sz=0.91)
            for k, line in ways.items():
                points = np.array([pt(*p) for p in line])
                cv2.polylines(right, [points], False, (78, 75, 71), 24, 16)
                cv2.polylines(
                    right, [points], False, colors.get(k, (145, 145, 145)), 2, 16
                )
            txt(right, "Eastbound", 16, 35, colors["E"])
            txt(right, "Westbound", 190, 35, colors["W"])
            txt(right, "Unresolved", 370, 35, colors["?"])
            for r in df[df.frame == f].itertuples():
                color = colors[r.chosen]
                x, y = round(r.x / 4), round(r.y / 4)
                cv2.circle(left, (x, y), 13, color, 3, 16)
                if r.id in (121, 18, 80):
                    txt(left, str(r.id), x - 16, y - 20, color)
                p = pt(r.e, r.n)
                if r.chosen != "?":
                    q = pt(r.snap_e, r.snap_n)
                    cv2.line(right, p, q, (210, 210, 210), 2, 16)
                    cv2.circle(right, q, 5, color, -1, 16)
                cv2.circle(right, p, 7, (20, 20, 20), -1, 16)
                cv2.circle(right, p, 7, color, 2, 16)
                if r.id in (121, 18, 80):
                    txt(right, str(r.id), p[0] - 15, p[1] - 14, color, 0.6)
            txt(right, "10 m", 25, 451)
            cv2.line(right, (25, 465), (81, 465), (240, 240, 240), 3)
            txt(
                right,
                "Map data (c) OpenStreetMap contributors  /  ODbL",
                22,
                517,
                sz=0.64,
            )
            txt(a, "Offline direction check   /   Not lane assignments", 22, 678)
            txt(a, "Ring: projection      Dot: matched road centreline", 988, 678)
            ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_network_video():
    import subprocess
    from network import (
        arms,
        cv2,
        features,
        ground,
        k,
        l2,
        links,
        mat,
        np,
        paint,
        pose,
        repo,
        root,
    )

    teal = (203, 229, 52)
    gold = (47, 186, 255)
    white = (242, 244, 242)
    sub = (179, 176, 168)
    ink = (30, 25, 22)
    colors = {"E": teal, "W": gold}

    def label(im, s, x, y, size=0.72, c=white):
        cv2.putText(im, s, (x, y), 0, size, c, 2, cv2.LINE_AA)

    def geo(line):
        return np.rint((ground(line) - [-111, 30]) * [4.3, -4.3] + [12, 8]).astype(
            np.int32
        )

    def paintmap(im, convert):
        layer = im.copy()
        for key, poly in links.items():
            pts = convert(poly)
            cv2.fillPoly(layer, [pts], colors[key[-1]])
        cv2.addWeighted(layer, 0.14, im, 0.86, 0, im)
        for key, poly in links.items():
            pts = convert(poly)
            cv2.polylines(im, [pts], True, colors[key[-1]], 2, 16)
        for line in arms.values():
            cv2.polylines(im, [convert(line)], False, white, 3, 16)
        cv2.polylines(im, [convert(paint)], False, (236, 136, 229), 3, 16)

    base = np.full((430, 600, 3), (40, 34, 29), np.uint8)
    paintmap(base, geo)
    for feat in features[7:]:
        if feat["properties"]["role"] != "observed through path":
            continue
        points = (
            np.radians(
                np.array(feat["geometry"]["coordinates"])
                - [pose.longitude, pose.latitude]
            )
            * l2.EARTH_RADIUS_M
            * [np.cos(np.radians(pose.latitude)), 1]
        )
        cv2.polylines(
            base,
            [np.rint((points - [-111, 30]) * [4.3, -4.3] + [12, 8]).astype(np.int32)],
            False,
            (175, 146, 149),
            1,
            16,
        )
    label(base, "N", 544, 40)
    cv2.arrowedLine(base, (552, 92), (552, 52), white, 2, 16, tipLength=0.3)
    label(base, "10 m", 20, 391, 0.61)
    cv2.line(base, (20, 404), (63, 404), white, 3)
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cap.set(1, 9890)
    ff = subprocess.Popen(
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
            "2040x972",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "road-network.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f in range(9890, 10190, 6):
            if f != 9890:
                for _ in range(5):
                    assert cap.grab()
            ok, img = cap.read()
            assert ok
            a = np.full((972, 2040, 3), ink, np.uint8)
            view = a[80:890, :1440]
            view[:] = cv2.resize(img, (1440, 810), interpolation=cv2.INTER_AREA)
            inv = np.linalg.inv(mat[f])

            def screen(line):
                return np.rint(
                    cv2.perspectiveTransform(
                        np.asarray(line, dtype=float)[None] / 0.375, inv
                    )[0]
                    * 0.375
                ).astype(np.int32)

            paintmap(view, screen)
            overlay = view.copy()
            for feat in features[7:]:
                track = k[k.track_id == int(feat["properties"]["name"])].sort_values(
                    "source_frame"
                )
                for _, part in track.groupby(track.source_frame.diff().ne(6).cumsum()):
                    if len(part) < 6 or len(part[part.link != ""]) < 6:
                        continue
                    pts = screen(part[["x", "y"]].to_numpy())
                    cv2.polylines(overlay, [pts], False, ink, 5, 16)
                    cv2.polylines(overlay, [pts], False, (227, 220, 220), 2, 16)
            cv2.addWeighted(overlay, 0.64, view, 0.36, 0, view)
            panel = a[80:510, 1440:]
            panel[:] = base
            g = k[k.source_frame == f]
            b = g[g.link != ""]
            for r in b.itertuples():
                c = colors[r.dir]
                x, y, u, v = np.rint(np.array([r.x1, r.y1, r.x2, r.y2]) * 0.375).astype(
                    int
                )
                pt = (round(r.center_x * 0.375), round(r.center_y * 0.375))
                cv2.circle(view, pt, 5, ink, -1, 16)
                cv2.circle(view, pt, 4, c, -1, 16)
                cv2.circle(
                    panel,
                    tuple(
                        np.rint(
                            (np.array([r.east, r.north]) - [-111, 30]) * [4.3, -4.3]
                            + [12, 8]
                        ).astype(int)
                    ),
                    4,
                    c,
                    -1,
                    16,
                )
                if r.track_id in (121, 18, 25, 80, 72):
                    cv2.rectangle(view, (x, y), (u, v), c, 2, 16)
                    s = f"{r.track_id} {r.dir}" + (" / " + r.lane if r.lane else "")
                    ty = y - 8 if r.track_id not in (12, 25, 67) else v + 25
                    tx = max(0, min(1430 - cv2.getTextSize(s, 0, 0.58, 2)[0][0], x))
                    cv2.rectangle(
                        view,
                        (tx - 3, ty - 18),
                        (tx + cv2.getTextSize(s, 0, 0.58, 2)[0][0] + 3, ty + 4),
                        ink,
                        -1,
                    )
                    label(view, s, tx, ty, 0.58, c)
            label(a, "BANER ROAD    /    NETWORK BINDING", 30, 51, 1.03)
            label(a, f"{f * 1001 / 30000:.1f} s     /     {f}", 1110, 50, 0.84, sub)
            label(a, "SRT ground plane   /   North up", 1474, 50, 0.89)
            label(a, "BANER ROAD    /    LIVE TRACKS", 1474, 560, 0.8)
            for j, (s, c, n) in enumerate(
                [
                    ("Eastbound link", teal, sum(b.dir == "E")),
                    ("Westbound link", gold, sum(b.dir == "W")),
                    ("No link assigned", sub, len(g) - len(b)),
                ]
            ):
                label(a, s, 1474, 609 + j * 43, 0.79, c)
                label(a, str(n), 1940, 609 + j * 43, 0.83, c)
            label(a, "MARKED STRETCH    /    EASTBOUND", 1474, 766, 0.72)
            for j, l in enumerate(["median", "outer"]):
                sel = b[b.lane == l]
                label(a, l.title(), 1474, 811 + 45 * j, 0.8)
                label(a, str(len(sel)) + " tracks", 1640, 811 + 45 * j, 0.76)
                label(
                    a,
                    (f"{sel.speed_kmh.median():.1f} km/h" if len(sel) else "n/a"),
                    1830,
                    811 + 45 * j,
                    0.76,
                    teal,
                )
            label(
                a,
                "Dots: assigned tracks     /     Boxes: selected IDs     /     Pink: visible lane split     /     Grey: 30 s through paths",
                28,
                940,
                0.74,
                sub,
            )
            label(a, "Estimated geometry   /   Median speed", 1474, 940, 0.72, sub)
            ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_verify_flow():
    from pathlib import Path
    import json
    import cv2
    import pandas as pd
    from collections import Counter
    import sys

    out = Path(__file__).resolve().parent / (
        "margin-flow"
        if "--margin" in sys.argv
        else "paint-flow"
        if "--paint" in sys.argv
        else "flow"
    )
    if "--riders" in sys.argv:
        out = out.parent / "rider-flow"
    if "--bus" in sys.argv:
        out = out.parent / "bus-flow"
    if "--classes" in sys.argv:
        out = out.parent / "class-flow"
    data = pd.read_csv(out / "tracks.csv")
    features = json.loads((out / "traffic.geojson").read_text())["features"]
    print(Counter(f["properties"]["role"] for f in features))
    for feat in features:
        geom = feat["geometry"]
        xy = geom["coordinates"]
        if geom["type"] == "Polygon":
            xy = xy[0]
            assert xy[0] == xy[-1]
        assert all(73.76 < x < 73.78 and 18.56 < y < 18.58 for x, y in xy)
    assert data.source_frame.nunique() == 150
    assert not data.duplicated(["source_frame", "track_id"]).any()
    assert data[data.lane.notna()].link.eq("NW-E").all()
    import numpy as np

    for feat in features:
        if feat["properties"]["role"] != "estimated lane":
            continue
        name = feat["properties"]["lane"]
        origin = np.array([73.77, 18.56])
        ring = ((np.array(feat["geometry"]["coordinates"][0]) - origin) * 1e5).astype(
            "float32"
        )
        points = (data.loc[data.lane == name, ["lon", "lat"]].to_numpy() - origin) * 1e5
        outside = sum(cv2.pointPolygonTest(ring, tuple(p), False) < 0 for p in points)
        print(name, len(points), "outside polygon", outside)
        assert outside == 0
    assert data[data.state == "branch"].travel.notna().all()
    for q in pd.read_csv(out / "slow-groups.csv").itertuples():
        ids = list(map(int, q.ids.split()))
        assert len(set(ids)) == len(ids) >= 2
        for i in ids:
            group = data[
                (data.track_id == i) & data.source_frame.between(q.frame - 30, q.frame)
            ]
            assert len(group) == 6 and group.speed_kmh.le(5).all()
            assert group.iloc[-1].lane == q.lane
    print(
        "Assigned", data.link.notna().sum(), "junction", data.state.eq("junction").sum()
    )
    ref = pd.read_csv(out.parent / "links.csv")
    if "--bus" in sys.argv or "--classes" in sys.argv:
        merged = pd.read_csv(out / "merged.csv")
        aliases = {
            (p.source_frame, int(i)): p.track_id
            for p in merged.itertuples()
            for i in p.members.split()
        }
        ref["id"] = [aliases.get((r.frame, r.id), r.id) for r in ref.itertuples()]
    check = ref.merge(
        data,
        left_on=["frame", "id"],
        right_on=["source_frame", "track_id"],
        validate="1:1",
    )
    print(
        "Correct, unresolved, total",
        sum(check.expected == check.direction),
        check.direction.isna().sum(),
        len(check),
    )
    assert len(check) == 197
    assert check.expected.eq(check.direction).all()
    cap = cv2.VideoCapture(str(out / "network.mp4"))
    n = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape == (972, 2040, 3) and image.std() > 15
        n += 1
    assert n == 50
    print("Video OK")


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "divider_video": run_divider_video,
        "flow_video": run_flow_video,
        "gate_review": run_gate_review,
        "link_check": run_link_check,
        "network_video": run_network_video,
        "verify_flow": run_verify_flow,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
