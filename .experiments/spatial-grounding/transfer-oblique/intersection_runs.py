"""Intersection runs: run one study per process; see README for inputs."""


def run_five():
    from arms import cv2, out, sys

    cv2.setNumThreads(2)
    if len(sys.argv) != 2:
        raise SystemExit("Usage: intersection_runs.py five path-to-reference-crop.png")
    img = cv2.imread(sys.argv[1])
    c = cv2.VideoCapture(str(out / "junction-review.mp4"))
    best = []
    for i in range(290):
        ok, a = c.read()
        a = cv2.resize(a[:720], (320, 180))
        for w in range(40, 85, 4):
            b = cv2.resize(img, (w, round(w * 440 / 566)), interpolation=cv2.INTER_AREA)
            _, score, _, (x, y) = cv2.minMaxLoc(
                cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
            )
            best.append((score, i, w, x, y))
    print(sorted(best, reverse=True)[:4])


def run_intersection_early():
    from geometry_local import cv2, mapping, np, out, stream, transform
    from approach_views import register

    cv2.setNumThreads(2)
    axes = [b.axis for b, p in stream("I").lanes if b.key.startswith("NW-E/paint")]
    v = (axes[1] - axes[0]) / 2
    corners = np.vstack([(axes[0] - v)[[0, -1]], (axes[1] + v)[[-1, 0]]])[[0, 3, 2, 1]]
    roads = []
    views = []
    mats = []
    errors = []
    frames = list(range(230 * 30, 276 * 30, 6))
    for f, a, h, n, e in register(frames):
        poly = transform(np.linalg.inv(mapping("I", h)), corners)
        mat = cv2.getPerspectiveTransform(
            np.float32(poly), np.float32([[0, 0], [64, 0], [64, 320], [0, 320]])
        )
        roads.append(cv2.warpPerspective(a, mat, (64, 320)))
        views.append(
            cv2.resize(a[:1200, 2240:], (640, 480), interpolation=cv2.INTER_AREA)
        )
        mats.append(mat @ np.array([[2.5, 0, 2240], [0, 2.5, 0], [0, 0, 1]]))
        errors.append(e)
    assert len(roads) == len(frames)
    np.savez(out / "early-I.npz", frames=frames, roads=roads, views=views, mats=mats)
    print(len(roads), max(errors))


def run_intersection_refs():
    from geometry_local import cv2, np, out

    d = np.load(out / "I-road.npz")
    a = d["roads"]
    for j, ts in enumerate([[285, 304, 315, 326], [339, 352, 372, 390]]):
        blocks = []
        for t in ts:
            i = (t - 276) * 5
            b = np.hstack([a[i - 5], a[i], a[i + 5]])
            b[::20, 64:68] = (0, 255, 255)
            blocks.append(np.pad(b, ((0, 0), (0, 8), (0, 0))))
        cv2.imwrite(
            str(out / f"trip{j}.jpg"), cv2.resize(np.hstack(blocks), (1200, 480))
        )


def run_intersection_split():
    from direction import features, longest, match, np, out, pd, profile, sys

    def split(roads):
        x = features(roads)
        energy = (x * x).mean(-1) + 144
        similarity = (x[2:] * x[:-2]).mean(-1) / np.sqrt(energy[2:] * energy[:-2])
        texture = np.lib.stride_tricks.sliding_window_view(similarity, 9, axis=0).mean(
            -1
        )
        a = [profile(im) for im in roads]
        raw = np.array([match(u, v)[1] for u, v in zip(a, a[1:])])
        flow = raw.reshape(-1, 16, 2, 3).mean(3)
        movement = np.lib.stride_tricks.sliding_window_view(flow, 10, axis=0).mean(-1)
        whole = np.lib.stride_tricks.sliding_window_view(raw.mean(2), 10, axis=0).mean(
            -1
        )
        return texture, movement, whole

    sys.argv = ["intersection", "--wide"]
    rows = []
    for clip in ["I-road", "early-I"]:
        d = np.load(out / (clip + ".npz"))
        roads = d["roads"]
        tex, mov, whole = split(roads)
        for i in [0, 100, len(roads) - 35]:
            for x, y in zip(split(roads[i : i + 35]), (tex, mov, whole)):
                assert np.allclose(x, y[i : i + 25])
        for f, t, m, w in zip(d["frames"][10:], tex, mov, whole, strict=True):
            for mode in ["whole", "halves", "texture"]:
                if mode == "whole":
                    masks = ((t.mean(1) >= 0.25) & (w.mean() < 0.20))[:, None]
                else:
                    masks = (t >= 0.35) & (
                        (m.mean(0).round(8) < 0.20) if mode == "halves" else True
                    )
                spans = [longest(z) for z in masks.T]
                if len(spans) == 1:
                    spans.append((0, 0))
                rows.append(
                    [
                        clip,
                        f,
                        mode,
                        *spans[0],
                        *spans[1],
                        *m.mean(0),
                        any(b - a >= 3 for a, b in spans),
                    ]
                )
    df = pd.DataFrame(
        rows, columns="clip frame mode lo0 hi0 lo1 hi1 flow0 flow1 active".split()
    )
    df.to_csv(out / "intersection_split.csv", index=False)
    prior = pd.read_csv(out / "direction.csv").query("road=='I' and gate==-1 and ready")
    assert np.array_equal(
        prior.active, df.query("clip=='I-road' and mode=='whole'").active
    )
    for mode, g in df.groupby("mode"):
        print(mode)
        for a, b in [(230, 276.25), (276.25, 294), (294, 310), (310, 365), (365, 400)]:
            z = g[(g.frame * 1.001 >= a * 30) & (g.frame * 1.001 < b * 30)]
            print(
                a,
                len(z),
                z.active.sum(),
                sum(z.active & ~z.active.shift(fill_value=False)),
                z[z.active].frame.min() * 1.001 / 30,
            )


def run_intersection_video():
    from geometry_local import cv2, np, out, pd, transform
    import subprocess

    df = pd.read_csv(out / "intersection_split.csv").set_index(["mode", "frame"])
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
            "1280x1040",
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
            str(out / "intersection_split.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    samples = []
    for clip, ts in [
        ("early-I", [248, 269]),
        ("I-road", [303, 318, 345, 357, 371, 394]),
    ]:
        d = np.load(out / (clip + ".npz"))
        views, mats = d["views"], d["mats"]
        for t in ts:
            for f in range(t * 30 - 72, t * 30 + 75, 6):
                i = list(d["frames"]).index(f)
                panels = []
                for mode, title in [
                    ("raw", "Intersection"),
                    ("whole", "Whole road + motion"),
                    ("halves", "Split + motion"),
                    ("texture", "Split texture only"),
                ]:
                    b = views[i].copy()
                    if mode != "raw":
                        r = df.loc[mode, f]
                        title += "   /   " + ("Queue" if r.active else "No queue")
                        for j, (lo, hi) in enumerate([(r.lo0, r.hi0), (r.lo1, r.hi1)]):
                            if hi - lo < 3:
                                continue
                            x = j * 32
                            y = 64 if mode == "whole" else x + 32
                            poly = transform(
                                np.linalg.inv(mats[i]),
                                np.float32(
                                    [
                                        [x, lo * 20],
                                        [y, lo * 20],
                                        [y, hi * 20],
                                        [x, hi * 20],
                                    ]
                                ),
                            )
                            cv2.polylines(
                                b,
                                [np.int32(poly)],
                                True,
                                (0, 195, 255) if not j else (255, 220, 40),
                                2,
                                16,
                            )
                    else:
                        s = f * 1.001 / 30
                        title += f"   {int(s // 60):02}:{s % 60:04.1f}"
                    b = cv2.copyMakeBorder(b, 40, 0, 0, 0, 0)
                    cv2.putText(b, title, (12, 27), 0, 0.68, (255, 255, 255), 1, 16)
                    panels.append(b)
                frame = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
                if f == t * 30:
                    samples.append(cv2.resize(frame, (320, 260)))
                p.stdin.write(frame.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(out / "intersection_split.mp4"))
    assert c.get(7) == 200 and all(c.grab() for _ in range(200))
    cv2.imwrite(
        str(out / "intersection_split.jpg"), np.hstack([samples[i] for i in (2, 4, 6)])
    )
    for m in ["whole", "halves", "texture"]:
        a = df.loc[m].query("frame*1.001>=9300").active
        print(m, a.sum(), (a & ~a.shift(fill_value=False)).sum())


def run_members_video():
    from members_I import cv2, data, labels, np, out, pd, prior, raw, transform
    import subprocess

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
            str(out / "members_I.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    d = np.load(out / "I-road.npz")
    views, mats = d["views"], d["mats"]
    D = data("extended")
    df = pd.read_csv(out / "extended-members.csv", keep_default_na=False).set_index(
        "frame"
    )
    samples = []
    for t in [285, 304, 315, 326, 339, 352, 372, 390]:
        for f in range(t * 30 - 90, t * 30 + 90, 6):
            i = list(d["frames"]).index(f)
            r = df.loc[f]
            panels = []
            for title, ids, active, tail in [
                (
                    "CausalLine + split texture",
                    prior.get(f, set()),
                    r.texture,
                    r.texture_tail,
                ),
                (
                    "Observed groups + texture",
                    set(map(int, r.ids.split())),
                    r.support,
                    r.member_tail,
                ),
            ]:
                b = views[i].copy()
                mat = np.linalg.inv(mats[i])
                if active and tail != "":
                    line = np.int32(
                        transform(
                            mat, np.float32([[0, float(tail)], [64, float(tail)]])
                        )
                    )
                    cv2.line(b, *line, (0, 195, 255), 3, 16)
                for v in D[f][3].itertuples():
                    if v.track_id in ids:
                        center = tuple(np.int32(raw(np.array([v.x, v.y]))))
                        cv2.circle(b, center, 6, (70, 255, 70), 2, 16)
                if f == t * 30:
                    for pt in labels["marks"][str(t)]:
                        point = transform(mat, np.array([pt]) / 1.5)[0]
                        cv2.drawMarker(
                            b,
                            tuple(np.int32(point)),
                            (255, 255, 255),
                            cv2.MARKER_CROSS,
                            13,
                            2,
                            16,
                        )
                b = cv2.copyMakeBorder(b, 60, 0, 0, 0, 0)
                sec = f * 1.001 / 30
                cv2.putText(
                    b,
                    title + ("   |   Queue" if active else "   |   No queue"),
                    (12, 24),
                    0,
                    0.62,
                    (255, 255, 255),
                    1,
                    16,
                )
                cv2.putText(
                    b,
                    f"{int(sec // 60):02}:{sec % 60:04.1f}   {len(ids)} members     + reference     amber: tail proxy",
                    (12, 49),
                    0,
                    0.53,
                    (210, 210, 210),
                    1,
                    16,
                )
                panels.append(b)
            frame = np.hstack(panels)
            if f == t * 30:
                samples.append(cv2.resize(frame, (480, 202)))
            for _ in range(6 if f == t * 30 else 1):
                p.stdin.write(frame.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(out / "members_I.mp4"))
    assert c.get(7) == 280 and all(c.grab() for _ in range(280))
    cv2.imwrite(str(out / "members_I.jpg"), np.vstack([samples[i] for i in (2, 3, 6)]))


def run_opening():
    from collect import multi
    from geometry_local import cv2, np, out, quad

    roads = []
    views = []
    mats = []
    errors = []
    for f, a, h, n, e in multi(0, 2820):
        mat = (
            cv2.getPerspectiveTransform(
                quad[[3, 2, 1, 0]], np.float32([[0, 0], [64, 0], [64, 320], [0, 320]])
            )
            @ h
        )
        roads.append(cv2.warpPerspective(a, mat, (64, 320)))
        views.append(a[400:848, 2540:2988].copy())
        mats.append(mat @ np.array([[1, 0, 2540], [0, 1, 400], [0, 0, 1]]))
        errors.append(e)
    print(len(roads), max(errors))
    np.savez(
        out / "O-road.npz",
        frames=np.arange(0, 2820, 6),
        roads=roads,
        views=views,
        mats=mats,
        errors=errors,
    )


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "five": run_five,
        "intersection_early": run_intersection_early,
        "intersection_refs": run_intersection_refs,
        "intersection_split": run_intersection_split,
        "intersection_video": run_intersection_video,
        "members_video": run_members_video,
        "opening": run_opening,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
