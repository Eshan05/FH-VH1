"""Comparison films: run one study per process; see README for inputs."""


def run_cold_video():
    from geometry_local import cv2, np, out, pd, transform
    import subprocess

    bg = (
        pd.read_csv(out / "restart.csv")
        .query("model=='bg'")
        .set_index(["road", "start", "frame"])
    )
    candidate = (
        pd.read_csv(out / "wide.csv")
        .query("threshold==0.35")
        .set_index(["road", "start", "frame"])
    )
    p = subprocess.Popen(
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
            "1280x540",
            "-r",
            "5",
            "-i",
            "-",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "cold.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    for k, start, ts in [
        ("O", 0, [40, 68, 83]),
        ("M", 94, [170, 200]),
        ("I", 375, [378, 392]),
    ]:
        d = np.load(out / (k + "-road.npz"))
        views, mats = d["views"], d["mats"]
        for t in ts:
            for f in range(t * 30 - 90, t * 30 + 90, 6):
                i = list(d["frames"]).index(f)
                panels = []
                for title, table in [
                    ("Fresh background", bg),
                    ("No background | road texture", candidate),
                ]:
                    b = views[i].copy()
                    r = table.loc[k, start, f]
                    if r.ready and r.active:
                        poly = transform(
                            np.linalg.inv(mats[i]),
                            np.float32(
                                [
                                    [0, r.lo * 20],
                                    [64, r.lo * 20],
                                    [64, r.hi * 20],
                                    [0, r.hi * 20],
                                ]
                            ),
                        )
                        cv2.polylines(b, [np.int32(poly)], True, (0, 195, 255), 2, 16)
                    if k != "I":
                        b = cv2.resize(b[130:310, 100:340], (640, 480))
                    b = cv2.copyMakeBorder(b, 60, 0, 0, 0, 0)
                    s = f * 1.001 / 30
                    state = (
                        "Warming up"
                        if not r.ready
                        else "Queue"
                        if r.active
                        else "No queue"
                    )
                    cv2.putText(
                        b,
                        title + "   /   " + state,
                        (12, 24),
                        0,
                        0.62,
                        (255, 255, 255),
                        1,
                        16,
                    )
                    desc = (
                        "Passing traffic"
                        if k == "O" and f >= 68 * 30
                        else {
                            "O": "Possible release",
                            "M": "Buildup",
                            "I": "Late restart",
                        }[k]
                    )
                    cv2.putText(
                        b,
                        f"{desc}   {int(s // 60):02}:{s % 60:04.1f}",
                        (12, 49),
                        0,
                        0.56,
                        (190, 190, 190),
                        1,
                        16,
                    )
                    panels.append(b)
                frame = np.hstack(panels)
                if f == t * 30:
                    samples.append(cv2.resize(frame, (480, 202)))
                p.stdin.write(frame.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(out / "cold.mp4"))
    assert c.get(7) == 210 and all(c.grab() for _ in range(210))
    cv2.imwrite(str(out / "cold.jpg"), np.vstack([samples[i] for i in (2, 5, 6)]))
    for t in [0, 94, 165, 215, 255, 276, 312, 345, 375]:
        a = candidate.reset_index().query("start==@t and ready")
        z = a[a.frame >= (t + 12) * 30]
        if t == 0:
            z = z[z.frame >= 68 * 30]
        if t in [94, 276]:
            z = z[z.frame * 1.001 < (143 if t == 94 else 294) * 30]
        print(
            t,
            len(z),
            z.active.sum(),
            bg.reset_index().query("start==@t and frame in @z.frame").active.sum(),
        )


def run_comparison_video():
    from geometry_local import (
        cv2,
        data,
        json,
        mapping,
        np,
        out,
        pd,
        refpoints,
        stream,
        transform,
    )
    import subprocess

    cv2.setNumThreads(2)
    proc = subprocess.Popen(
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
            "1280x960",
            "-r",
            "10",
            "-i",
            "-",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    frames = 0
    for key, name, times in [
        ("M", "Multi_Road", [130, 165, 255, 300]),
        ("I", "Intersection", [282, 304, 321, 327, 350, 380, 397]),
    ]:
        c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        D = data("M" if key == "M" else "extended")
        q = pd.read_csv(out / (key + "-compare-groups.csv"), dtype={"ids": str})
        if key == "M":
            q = q[(q.width == 10.5) & (q.length == 40)]
        groups = {
            (model, f): set(map(int, " ".join(g.ids).split()))
            for (model, f), g in q.groupby(["model", "frame"])
        }
        refs = json.loads((out / "reference.json").read_text())[key]
        x, y, w, h = (2600, 490, 280, 210) if key == "M" else (2240, 0, 1600, 1200)

        def pt(a):
            return tuple(np.int32(np.round((a - [x, y]) * 640 / w)))

        lanes = stream(key).lanes
        for t in times:
            c.set(1, t * 30 - 60)
            for f in range(t * 30 - 60, t * 30 + 60, 6):
                ok, a = c.read()
                assert ok
                for _ in range(5):
                    c.grab()
                H, n, e, p, d = D[f]
                base = cv2.resize(
                    a[y : y + h, x : x + w],
                    (640, 480),
                    interpolation=cv2.INTER_AREA if key == "I" else cv2.INTER_CUBIC,
                )
                b = np.tile(base, (2, 2, 1))
                sec = f * 1.001 / 30
                polys = [
                    transform(np.linalg.inv(mapping(key, H)), poly)
                    for band, poly in lanes
                    if key == "M" or band.key.startswith("NW-E/paint")
                ]
                for i, (model, title) in enumerate(
                    [
                        (
                            "raw",
                            f"{name}  {int(sec // 60):02}:{sec % 60:04.1f}   + reference",
                        ),
                        ("Q0", "QueueStream 0"),
                        ("Q1", "QueueStream 1"),
                        ("CL", "CausalLine"),
                    ]
                ):
                    u, v = i % 2 * 640, i // 2 * 480
                    z = b[v : v + 480, u : u + 640]
                    if i:
                        ids = groups.get((model, f), set())
                        title += f"    {len(ids)} queued"
                        for poly in polys:
                            cv2.polylines(
                                z,
                                [np.array(list(map(pt, poly)))],
                                True,
                                (180, 140, 120),
                                1,
                                16,
                            )
                        for r in p.itertuples():
                            hit = r.track_id in ids
                            cv2.circle(
                                z,
                                pt(np.array([r.x, r.y])),
                                7 if hit else 3,
                                (40, 255, 60) if hit else (255, 220, 20),
                                3 if hit else 1,
                                16,
                            )
                    elif f == t * 30 and str(t) in refs:
                        for point in refpoints(key, t):
                            cv2.drawMarker(
                                z,
                                pt(point),
                                (255, 255, 255),
                                cv2.MARKER_CROSS,
                                14,
                                2,
                                16,
                            )
                    z[:34] = 20
                    cv2.putText(z, title, (12, 24), 0, 0.63, (245, 245, 245), 1, 16)
                    if i:
                        cv2.putText(
                            z, "tracks", (456, 24), 0, 0.55, (255, 220, 20), 1, 16
                        )
                        cv2.putText(
                            z, "queue", (540, 24), 0, 0.55, (40, 255, 60), 1, 16
                        )
                if f == t * 30:
                    samples.append(cv2.resize(b, (320, 240)))
                for _ in range(12 if f == t * 30 else 2):
                    proc.stdin.write(b.tobytes())
                    frames += 1
        c.release()
    proc.stdin.close()
    assert proc.wait() == 0
    c = cv2.VideoCapture(str(out / "comparison.mp4"))
    assert int(c.get(7)) == frames == 550 and all(c.grab() for _ in range(frames))
    cv2.imwrite(
        str(out / "comparison.jpg"),
        np.vstack([np.hstack(samples[i : i + 3]) for i in (2, 5, 8)]),
    )


def run_direction_video():
    from direction import cv2, match, np, out, pd, profile, transform
    import subprocess

    df = pd.read_csv(out / "direction.csv")
    for k, start in [("M", 158), ("I", 310)]:
        for gate in [1.1, -1]:
            z = df[
                (df.road == k) & (df.gate == gate) & (df.frame * 1.001 >= start * 30)
            ]
            print(
                k,
                gate,
                "runs",
                sum(z.active & ~z.active.shift(fill_value=False)),
                "first",
                z[z.active].frame.min() * 1.001 / 30,
            )
    data = df.set_index(["road", "frame", "gate"])
    p = subprocess.Popen(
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
            "1280x540",
            "-r",
            "5",
            "-i",
            "-",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "direction.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    for k, ts in [("O", [56, 80, 90]), ("M", [100, 174, 250]), ("I", [314, 345, 385])]:
        d = np.load(out / (k + "-road.npz"))
        views, mats, roads = d["views"], d["mats"], d["roads"]
        if k != "I":
            roads = roads[:, ::-1]
        for t in ts:
            for f in range(t * 30 - 75 + 3, t * 30 + 75, 6):
                i = list(d["frames"]).index(f)
                panels = []
                v, fast = match(profile(roads[i - 1]), profile(roads[i]))
                for title, gate in [
                    ("Texture only", 1.1),
                    ("Directional experiment", -1),
                ]:
                    b = views[i].copy()
                    r = data.loc[k, f, gate]
                    mat = np.linalg.inv(mats[i])
                    if r.active:
                        poly = transform(
                            mat,
                            np.float32(
                                [
                                    [0, r.lo * 20],
                                    [64, r.lo * 20],
                                    [64, r.hi * 20],
                                    [0, r.hi * 20],
                                ]
                            ),
                        )
                        cv2.polylines(b, [np.int32(poly)], True, (0, 195, 255), 2, 16)
                    if k != "I":
                        b = cv2.resize(b[130:310, 100:340], (640, 480))
                        mat = (
                            np.array(
                                [
                                    [640 / 240, 0, -100 * 640 / 240],
                                    [0, 480 / 180, -130 * 480 / 180],
                                    [0, 0, 1],
                                ]
                            )
                            @ mat
                        )
                    if gate == -1:
                        for y in range(16):
                            cols = np.flatnonzero(fast[y])
                            if len(cols) < 2:
                                continue
                            x = 12 + 8 * cols[len(cols) // 2]
                            a = 10 + 20 * y
                            seg = np.float32([[x, a - np.median(v[y, cols])], [x, a]])
                            if k != "I":
                                seg[:, 1] = 319 - seg[:, 1]
                            u, w = np.int32(transform(mat, seg))
                            cv2.arrowedLine(
                                b,
                                tuple(u),
                                tuple(w),
                                (255, 240, 0),
                                2,
                                16,
                                tipLength=0.4,
                            )
                    b = cv2.copyMakeBorder(b, 60, 0, 0, 0, 0)
                    s = f * 1.001 / 30
                    cv2.putText(
                        b,
                        title + ("   |   Queue" if r.active else "   |   No queue"),
                        (12, 24),
                        0,
                        0.62,
                        (255, 255, 255),
                        1,
                        16,
                    )
                    desc = "Intersection" if k == "I" else "Multi_Road"
                    cv2.putText(
                        b,
                        f"{desc}   {int(s // 60):02}:{s % 60:04.1f}"
                        + (
                            f"    Forward evidence: {r.motion:.0%}"
                            if gate == -1
                            else ""
                        ),
                        (12, 49),
                        0,
                        0.56,
                        (190, 190, 190),
                        1,
                        16,
                    )
                    panels.append(b)
                frame = np.hstack(panels)
                if f == t * 30:
                    samples.append(cv2.resize(frame, (480, 202)))
                p.stdin.write(frame.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(out / "direction.mp4"))
    assert c.get(7) == 225 and all(c.grab() for _ in range(225))
    cv2.imwrite(str(out / "direction.jpg"), np.vstack([samples[i] for i in (1, 4, 7)]))


def run_reel():
    from geometry_local import (
        cv2,
        data,
        mapping,
        np,
        out,
        pd,
        quad,
        refpoints,
        stream,
        transform,
    )
    import subprocess

    cv2.setNumThreads(2)
    proc = subprocess.Popen(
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
            "1280x600",
            "-r",
            "10",
            "-i",
            "-",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "transfer.mp4"),
        ],
        stdin=subprocess.PIPE,
    )

    def label(a, s, x, y, color=(245, 245, 245)):
        cv2.putText(a, s, (x, y), 0, 0.56, color, 1, 16)

    samples = []
    for key, name, times in [
        ("M", "Multi_Road", [100, 152, 189, 215, 300]),
        ("I", "Intersection", [282, 304, 312, 321, 327]),
    ]:
        c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        D = data(key)
        q = pd.read_csv(out / (key + "-groups.csv"), dtype={"ids": str})
        if key == "I":
            q = q[q.band.str.startswith("NW-E/paint", na=False)]
        members = {
            f: set(map(int, " ".join(g.ids).split()))
            for f, g in q.groupby("source_frame")
        }
        x, y, w, h = (2600, 490, 280, 210) if key == "M" else (2240, 0, 1600, 1200)

        def pt(a):
            return tuple(np.int32(np.round((a - [x, y]) * 640 / w)))

        for t in times:
            c.set(1, t * 30 - 60)
            for f in range(t * 30 - 60, t * 30 + 60, 6):
                ok, a = c.read()
                assert ok
                for _ in range(5):
                    c.grab()
                H, n, e, p, d = D[f]
                b = np.full((600, 1280, 3), 20, np.uint8)
                b[54:534, :640] = cv2.resize(
                    a[y : y + h, x : x + w],
                    (640, 480),
                    interpolation=cv2.INTER_AREA if key == "I" else cv2.INTER_CUBIC,
                )
                z = b[54:534, 640:]
                z[:] = b[54:534, :640]
                if key == "M":
                    polys = [transform(np.linalg.inv(H), quad)]
                else:
                    polys = [
                        transform(np.linalg.inv(mapping(key, H)), poly)
                        for band, poly in stream(key).lanes
                        if band.key.startswith("NW-E/paint")
                    ]
                for poly in polys:
                    cv2.polylines(
                        z, [np.array(list(map(pt, poly)))], True, (200, 150, 130), 1, 16
                    )
                ids = members.get(f, set())
                for point in d:
                    cv2.circle(z, pt(point), 2, (0, 180, 255), -1, 16)
                for r in p.itertuples():
                    hit = r.track_id in ids
                    cv2.circle(
                        z,
                        pt(np.array([r.x, r.y])),
                        7 if hit else 4,
                        (80, 255, 95) if hit else (255, 215, 0),
                        2 if hit else 1,
                        16,
                    )
                if f == t * 30 and t != 327:
                    for point in refpoints(key, t):
                        cv2.drawMarker(
                            z, pt(point), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, 16
                        )
                sec = f * 1.001 / 30
                label(
                    b,
                    f"{name}   {int(sec // 60):02}:{sec % 60:04.1f}    |    Native crop enlarged"
                    if key == "M"
                    else f"{name}   {int(sec // 60):02}:{sec % 60:04.1f}    |    Raw approach",
                    18,
                    34,
                )
                label(
                    b,
                    f"Queue members: {len(ids)}    |    "
                    + (
                        "Reference instant"
                        if f == t * 30 and t != 327
                        else "Bounded replay"
                    ),
                    660,
                    34,
                )
                for j, (txt, col) in enumerate(
                    [
                        ("Detection", (0, 180, 255)),
                        ("Tracked", (255, 215, 0)),
                        ("Queued", (80, 255, 95)),
                        ("+ Visible reference at freeze", (255, 255, 255)),
                    ]
                ):
                    label(b, txt, [18, 180, 330, 482][j], 572, col)
                if key == "I":
                    label(b, "Left of tile excluded from scoring", 940, 572)
                if f == t * 30:
                    samples.append(cv2.resize(b, (480, 225)))
                for _ in range(12 if f == t * 30 else 2):
                    proc.stdin.write(b.tobytes())
        c.release()
    proc.stdin.close()
    assert proc.wait() == 0
    c = cv2.VideoCapture(str(out / "transfer.mp4"))
    assert int(c.get(7)) == 500
    assert sum(c.grab() for _ in range(500)) == 500
    cv2.imwrite(
        str(out / "reel.jpg"),
        np.vstack([np.hstack(samples[i : i + 2]) for i in range(0, 10, 2)]),
    )


def run_restart_video():
    from geometry_local import cv2, json, np, out, pd, transform
    import subprocess

    df = pd.read_csv(out / "restart.csv")
    labels = json.loads((out / "tail_labels.json").read_text())
    p = subprocess.Popen(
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
            "1280x540",
            "-r",
            "5",
            "-i",
            "-",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "restart.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    count = 0
    for k, start, times in [
        ("O", 0, [24, 51, 85]),
        ("M", 94, [160, 185, 220]),
        ("I", 375, [390, 396]),
    ]:
        d = np.load(out / (k + "-road.npz"))
        views, mats = d["views"], d["mats"]
        rows = df[(df.road == k) & (df.start == start)].set_index(["model", "frame"])
        for t in times:
            for f in range(t * 30 - 90, t * 30 + 90, 6):
                i = list(d["frames"]).index(f)
                panels = []
                for j, model in enumerate(
                    ["bg" if k == "I" else "raw", "saved" if k == "I" else "bg"]
                ):
                    b = views[i].copy()

                    def line(lo, hi, color):
                        poly = transform(
                            np.linalg.inv(mats[i]),
                            np.float32(
                                [
                                    [0, lo * 20],
                                    [64, lo * 20],
                                    [64, hi * 20],
                                    [0, hi * 20],
                                ]
                            ),
                        )
                        cv2.polylines(b, [np.int32(poly)], True, color, 2, 16)

                    title = "Source"
                    if model != "raw":
                        r = rows.loc[(model, f)]
                        title = (
                            "Stored background"
                            if model == "saved"
                            else "Fresh background"
                        ) + ("  |  Queue" if r.active else "  |  No queue")
                        if r.active:
                            line(r.lo, r.hi, (0, 195, 255))
                    elif k == "M" and f == t * 30:
                        line(*labels[k][str(t)], (255, 225, 20))
                        title = "Approximate visible tail range"
                    if k != "I":
                        b = cv2.resize(b[130:310, 100:340], (640, 480))
                    b = cv2.copyMakeBorder(b, 60, 0, 0, 0, 0)
                    s = f * 1.001 / 30
                    cv2.putText(b, title, (12, 24), 0, 0.65, (255, 255, 255), 1, 16)
                    desc = {
                        "M": "Buildup",
                        "I": "Late restart",
                        "O": "Opening traffic",
                    }[k]
                    cv2.putText(
                        b,
                        f"{desc}   {int(s // 60):02}:{s % 60:04.1f}",
                        (12, 49),
                        0,
                        0.56,
                        (190, 190, 190),
                        1,
                        16,
                    )
                    panels.append(b)
                frame = np.hstack(panels)
                if f == t * 30:
                    samples.append(cv2.resize(frame, (480, 202)))
                for _ in range(6 if k == "M" and f == t * 30 else 1):
                    p.stdin.write(frame.tobytes())
                    count += 1
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(out / "restart.mp4"))
    assert c.get(7) == count == 255 and all(c.grab() for _ in range(count))
    cv2.imwrite(str(out / "restart.jpg"), np.vstack([samples[i] for i in (2, 4, 6)]))


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "cold_video": run_cold_video,
        "comparison_video": run_comparison_video,
        "direction_video": run_direction_video,
        "reel": run_reel,
        "restart_video": run_restart_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
