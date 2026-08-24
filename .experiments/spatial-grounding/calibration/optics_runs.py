"""Optics runs: run one study per process; see README for inputs."""


def run_anchor_audit():
    """Compare anchor conventions on exactly the same stabilized detections."""
    from scene import root, repo, capfile, cv2, H, transform, np, pd
    import subprocess

    k = pd.read_csv(repo / "artifacts/l3/approach30/kinematics.csv")
    k = k[k.kinematics_valid & ~k.class_name.isin(["person", "bicycle"])].copy()
    mats = {
        int(a[0]): a[1:].reshape(3, 3)
        for a in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mats[9890] = np.eye(3)
    for f, g in k.groupby("source_frame"):

        def ground(prefix):
            return transform(H, transform(mats[f], g[[prefix + "_x", prefix + "_y"]]))

        np.testing.assert_allclose(
            ground("bottom"),
            transform(H, g[["projection_x", "projection_y"]]),
            atol=1e-5,
        )
        k.loc[g.index, "separation_m"] = np.linalg.norm(
            ground("center") - ground("bottom"), axis=1
        )
    print(len(k), k.separation_m.quantile([0.5, 0.95]))
    summary = k.groupby("class_name").separation_m.agg(["size", "median"])
    summary.to_csv(root / "anchors.csv")
    print(summary)
    cap = cv2.VideoCapture(str(capfile))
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
            "960x540",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "anchors.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(40):
            if i:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            # Centre crop at half resolution to make the two points visible.
            view = cv2.resize(
                im[540:1620, 960:2880], (960, 540), interpolation=cv2.INTER_AREA
            )
            colors = [(45, 197, 255), (216, 244, 46)]
            for r in k[k.source_frame == 9890 + i * 6].itertuples():
                a, b = np.rint(
                    (
                        np.array([[r.bottom_x, r.bottom_y], [r.center_x, r.center_y]])
                        - [960, 540]
                    )
                    / 2
                ).astype(int)
                cv2.line(view, a, b, (10, 10, 10), 3, 16)
                for p, color in zip([a, b], colors):
                    cv2.circle(view, p, 6, (10, 10, 10), -1, 16)
                    cv2.circle(view, p, 4, color, -1, 16)
            view[:46] = 18
            for j, title in enumerate(["L2  /  box bottom", "L4  /  box centre"]):
                cv2.putText(view, title, (30 + j * 460, 32), 0, 0.8, colors[j], 2, 16)
            ff.stdin.write(view.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_drift():
    from register import (
        H,
        M,
        capfile,
        cv2,
        en,
        homography,
        np,
        pair,
        pd,
        repo,
        root,
        side,
        tel,
        transform,
    )
    import subprocess

    # Handpicked pavement/curb check patches, NOT registration inputs.
    probes = (
        np.array(
            [
                [140, 604],
                [351, 495],
                [482, 426],
                [531, 548],
                [502, 507],
                [760, 440],
                [778, 452],
                [489, 299],
                [996, 165],
                [1035, 87],
                [450, 604],
                [299, 405],
            ]
        )
        * 3.2
    )
    ref = transform(H, probes)
    mat = {
        int(r[0]): r[1:].reshape(3, 3)
        for r in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mat[9890] = np.eye(3)
    cap = cv2.VideoCapture(str(capfile))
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
            "1600x600",
            "-r",
            "5000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "roads.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    rows = []
    try:
        for i in range(150):
            f = 9890 + i * 6
            if i:
                for _ in range(5):
                    assert cap.grab()
            ok, im = cap.read()
            assert ok
            now = tel.iloc[(tel.time_seconds - f * 1001 / 30000).abs().argmin()]
            ht = homography(now)
            ht[:2] += en([now.longitude, now.latitude])[:, None] * ht[2]
            if i % 5 == 0:
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                if i == 0:
                    base = gray
                for j, (x, y) in enumerate(probes.round().astype(int)):
                    patch = base[y - 24 : y + 25, x - 24 : x + 25]
                    search = gray[y - 104 : y + 105, x - 104 : x + 105]
                    s = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
                    _, q, _, (u, v) = cv2.minMaxLoc(s)
                    s[max(v - 6, 0) : v + 7, max(u - 6, 0) : u + 7] = 0
                    if q < 0.8 or q - s.max() < 0.06:
                        continue
                    pt = [[x + u - 80, y + v - 80]]
                    rows.append(
                        [
                            f,
                            j,
                            q,
                            *[
                                np.linalg.norm(transform(h, pt)[0] - ref[j])
                                for h in (ht, H @ mat[f])
                            ],
                        ]
                    )
            if i not in range(0, 25) and i not in range(125, 150):
                continue
            a = np.full((600, 1600, 3), (24, 20, 18), np.uint8)
            small = cv2.resize(im, (800, 450), interpolation=cv2.INTER_AREA)
            for j, h in enumerate([H @ mat[f], M @ H @ mat[f]]):
                view = a[70:520, j * 800 : j * 800 + 800]
                view[:] = small
                for _, key, line in pair + [side]:
                    pts = transform(np.linalg.inv(h), line) / 4.8
                    c = (43, 198, 249) if j == 0 else (206, 241, 57)
                    cv2.polylines(view, [np.int32(pts)], False, (20, 16, 12), 4, 16)
                    cv2.polylines(view, [np.int32(pts)], False, c, 2, 16)
                cv2.putText(
                    a,
                    ["Telemetry + stabilization", "Same projection + road fit"][j],
                    (22 + j * 800, 46),
                    0,
                    0.91,
                    (245, 245, 245),
                    2,
                    16,
                )
            cv2.putText(
                a,
                f"{f * 1001 / 30000:.1f} s    /    OSM road centrelines, not lane boundaries",
                (22, 569),
                0,
                0.78,
                (240, 240, 240),
                2,
                16,
            )
            cv2.putText(
                a,
                "Map: OpenStreetMap contributors",
                (1100, 569),
                0,
                0.78,
                (240, 240, 240),
                2,
                16,
            )
            ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0
    d = pd.DataFrame(
        rows, columns=["frame", "patch", "correlation", "telemetry", "stabilized"]
    )
    d.to_csv(root / "drift.csv", index=False)
    print(d.groupby("patch").size())
    print(d[d.frame > 9890][["telemetry", "stabilized"]].quantile([0.5, 0.95, 1]))


def run_gravity():
    """Infer down from vertical-line consensus across the two views, independently of the map."""
    from camera_fit import load_points, solve, relpose
    from camera_fit import multi_file, capfile, read_at, multi, tel, cv2, root, intrinsic
    from scene import np, pd, pose
    from scipy.optimize import least_squares

    def segments(gray):
        raw = cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1, 4)
        length = np.linalg.norm(raw[:, 2:] - raw[:, :2], axis=1)
        # One vote per spatial cell and orientation bin limits the influence of repeated textures.
        tall = raw[(length > 90) & (raw[:, 1] > 230) & (raw[:, 3] > 230)]
        tall = tall[np.argsort(-np.linalg.norm(tall[:, 2:] - tall[:, :2], axis=1))]
        c = (tall[:, :2] + tall[:, 2:]) / 2
        a = np.mod(np.arctan2(tall[:, 3] - tall[:, 1], tall[:, 2] - tall[:, 0]), np.pi)
        return tall[np.unique(np.c_[c // 120, a // 0.1], axis=0, return_index=True)[1]]

    def lines(v):
        d = v[:, 2:] - v[:, :2]
        length = np.linalg.norm(d, axis=1)
        return (v[:, 2:] + v[:, :2]) / 2, d[:, ::-1] * [-1, 1] / length[:, None], length

    def estimate(views, f, ref=pose):
        terms = []
        for seg, R in views:
            c, n, le = lines(seg)
            terms.append((c, n, np.clip(le / 150, 0.6, 2), intrinsic(f) @ R))

        def offsets(z):
            pitch, roll = np.radians(z)
            down = np.array(
                [
                    np.cos(pitch) * np.sin(roll),
                    np.cos(pitch) * np.cos(roll),
                    -np.sin(pitch),
                ]
            )
            for c, n, w, B in terms:
                ray = B @ down
                u = ray[:2] - ray[2] * c
                err = np.sum(u * n, axis=1) / np.maximum(
                    np.linalg.norm(u, axis=1), 1e-9
                )
                yield err, w

        def score(z):
            return sum(
                (w / (1 + (e / 0.009) ** 2)).sum() / len(w) for e, w in offsets(z)
            )

        grid = [
            (p, r)
            for p in np.arange(
                ref.gimbal_pitch_deg - 6, ref.gimbal_pitch_deg + 6.1, 0.25
            )
            for r in np.arange(-4, 4.1, 0.25)
        ]
        z = max(grid, key=score)

        def residual(z):
            return np.concatenate(
                [np.sqrt(w / len(w)) * e / np.hypot(0.009, e) for e, w in offsets(z)]
            )

        ans = least_squares(residual, z).x
        return ans, [abs(e) < 0.012 for e, w in offsets(ans)]

    def run(sec):
        points, R = load_points(sec)
        z, _ = solve(points, R)
        a, pa = read_at(capfile, tel, sec)
        b, _ = read_at(multi_file, multi, sec if sec <= 300 else 0)
        views = [(segments(a), np.eye(3)), (segments(b), relpose(z, R))]
        for use in [views[:1], views[1:], views]:
            ans, idx = estimate(use, z[0], pa)
            print(sec, ans.round(3), [(int(np.sum(m)), len(m)) for m in idx])
        images = []
        for gray, (v, _), ids in zip([a, b], views, idx):
            im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for x, y, X, Y in v[ids].astype(int):
                cv2.line(im, (x, y), (X, Y), (40, 250, 240), 9, 16)
            images.append(cv2.resize(im, (800, 450), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(root / f"gravity-{sec}.jpg"), np.vstack(images))
        return [sec, *ans]

    result = [run(s) for s in [330, 0, 120, 240]]
    pd.DataFrame(result, columns=["sec", "pitch", "roll"]).to_csv(
        root / "gravity.csv", index=False
    )


def run_lens():
    from scene import cv2, np, repo, root, pd

    def edges(im, pitch):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        raw = cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1, 4)
        a, b = raw[:, :2], raw[:, 2:]
        length = np.linalg.norm(b - a, axis=1)
        dx, dy = (b - a).T
        x, y = ((a + b) / 2 - [1920, 1080]).T
        t = np.tan(np.radians(pitch))
        ok = (
            (length > 75)
            & (abs(x) > 400)
            & (abs(dx) > 10)
            & (abs(dy) > 20)
            & (y > -840)
        )
        f = (y[ok] - x[ok] * dy[ok] / dx[ok]) * t
        return raw[ok], f, length[ok]

    def estimate(im, pitch):
        lines, f, length = edges(im, pitch)
        grid = np.arange(1200, 4201, 10)
        score = np.minimum(length, 300) @ np.maximum(
            0, 1 - abs(f[:, None] - grid) / 140
        )
        best = grid[score.argmax()]
        use = abs(f - best) < 140
        return best, lines[use], f[use], length[use]

    rows = []
    for name, pitch in [("Intersection", 63.1), ("Multi_Road", 18.5)]:
        cap = cv2.VideoCapture(
            str(repo / "artifacts/originals" / (name + "_Merged.MP4"))
        )
        for sec in [0, 120, 240]:
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
            ok, im = cap.read()
            assert ok
            best, lines, f, length = estimate(im, pitch)
            print(name, sec, best, len(lines), np.percentile(f, [25, 50, 75]))
            for line, fi, w in zip(lines, f, length):
                rows.append([name, sec, *line, fi, w])
                cv2.line(
                    im,
                    tuple(line[:2].astype(int)),
                    tuple(line[2:].astype(int)),
                    (0, 240, 255),
                    7,
                )
            if not sec:
                cv2.imwrite(
                    str(root / (name + "-edges.jpg")), cv2.resize(im, (800, 450))
                )
        cap.release()
    pd.DataFrame(rows, columns="clip seconds x1 y1 x2 y2 f length".split()).to_csv(
        root / "lens.csv", index=False
    )


def run_scale_check():
    """Test a single scale factor without sharing endpoints between fit and test."""
    import itertools
    import subprocess
    from scene import root, repo, C, H, transform, capfile, cv2, np, pd

    marks = pd.read_csv(root / "checks.csv")
    assert len(marks) == 4 and marks.landmark.is_unique
    a, b = [
        transform(np.linalg.inv(C), marks[cols])
        for cols in (["x", "y"], ["ref_x", "ref_y"])
    ]

    def length(p, ij):
        i, j = ij
        return np.linalg.norm(p[i] - p[j])

    rows = []
    for pair in itertools.combinations(range(4), 2):
        test = sorted(set(range(4)) - set(pair))
        factor = length(b, pair) / length(a, pair)
        raw, ref = length(a, test), length(b, test)
        label = lambda indices: "".join("ABCD"[i] for i in indices)
        rows.append(
            [
                label(pair),
                label(test),
                factor,
                raw,
                ref,
                abs(raw - ref),
                abs(raw * factor - ref),
            ]
        )
    df = pd.DataFrame(
        rows, columns="fit check scale projected reference before after".split()
    )
    print(df.round(3).to_string(index=False))
    print(df[["before", "after"]].median())
    df.to_csv(root / "scale_check.csv", index=False)
    mats = {
        int(r[0]): r[1:].reshape(3, 3)
        for r in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mats[9890] = np.eye(3)
    cap = cv2.VideoCapture(str(capfile))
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
            "960x540",
            "-r",
            "10000/1001",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "scale.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(90):
            if i:
                for _ in range(2):
                    assert cap.grab()
            ok, frame = cap.read()
            assert ok
            pts = transform(np.linalg.inv(H @ mats[9890 + i * 3]), a) / 4
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            frame[:65] = frame[447:] = (22, 22, 22)
            row = df.iloc[[0, 1, 2][i // 30]]

            def title(s, x, y, color=(240, 240, 240)):
                cv2.putText(frame, s, (x, y), 0, 0.64, color, 1, cv2.LINE_AA)

            title(
                "Scale transfer test   /   Approximate satellite landmarks, not surveyed distances",
                20,
                40,
            )
            for j, (pair, color) in enumerate(
                [(row.fit, (55, 201, 255)), (row.check, (205, 237, 55))]
            ):
                p, q = [tuple(np.rint(pts["ABCD".index(c)]).astype(int)) for c in pair]
                for col, w in [((10, 10, 10), 6), (color, 3)]:
                    cv2.line(frame, p, q, col, w, 16)
                for c, (x, y) in zip(pair, [p, q]):
                    cv2.circle(frame, (x, y), 13, (15, 15, 15), -1, 16)
                    title(c, x - 6, y + 7, color)
                title(
                    (
                        f"Fit {pair}: {row.scale:.2f}x"
                        if not j
                        else f"Test {pair}: {row.projected:.1f} m projected, {row.reference:.1f} m satellite"
                    ),
                    20 + 240 * j,
                    479,
                    color,
                )
            title(
                f"Test distance mismatch:  {row.before:.1f} m before  /  {row.after:.1f} m after scaling",
                20,
                518,
            )
            ff.stdin.write(frame.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_terrain():
    """Read small COG windows at road stations. No storage of full DEMs or imagery."""
    import json
    import math
    from pathlib import Path
    from time import sleep
    from urllib.parse import urlencode
    from urllib.request import urlopen

    import numpy as np
    import rasterio
    from rasterio.windows import Window

    ROOT = Path(__file__).resolve().parent

    def sources(lat, lon):
        def tile(step):
            x, y = math.floor(lon / step) * step, math.floor(lat / step) * step

            def key(a, b):
                return f"{'N' if b >= 0 else 'S'}{abs(b):02d}{'E' if a >= 0 else 'W'}{abs(a):03d}"

            return key(x, y), key(x + step, y + step)

        name = tile(1)[0]
        fab = "-".join(tile(10)) + "_FABDEM_V1-2"
        cop = f"Copernicus_DSM_COG_10_{name[:3]}_00_{name[3:]}_00_DEM"
        return {
            "egm08": "https://cdn.proj.org/us_nga_egm08_25.tif",
            "egm96": "https://cdn.proj.org/us_nga_egm96_15.tif",
            "cop30": f"https://copernicus-dem-30m.s3.amazonaws.com/{cop}/{cop}.tif",
            "fab30": f"https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/{fab}/{name}_FABDEM_V1-2.tif",
        }

    def sample(data, transform, lat, lon):
        # Rasterio's inverse affine returns coordinates relative to the corner.
        x, y = ~transform * (lon, lat)
        x, y = x - 0.5, y - 0.5
        i, j = math.floor(x), math.floor(y)
        if not (0 <= i < data.shape[1] - 1 and 0 <= j < data.shape[0] - 1):
            raise ValueError("Station outside interpolation window")
        a, b = x - i, y - j
        return float(np.array([1 - b, b]) @ data[j : j + 2, i : i + 2] @ [1 - a, a])

    def sample_grid(url, points):
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="25"
        ):
            with rasterio.open(url) as ds:
                if ds.crs.to_epsg() not in (4326, 4979):
                    raise ValueError("Need geographic WGS84 grids")
                rows, cols = zip(*(ds.index(lon, lat) for lat, lon in points.values()))
                win = Window(
                    min(cols) - 2,
                    min(rows) - 2,
                    max(cols) - min(cols) + 5,
                    max(rows) - min(rows) + 5,
                )
                grid = ds.read(1, window=win, masked=True).astype(float).filled(np.nan)
                t = ds.window_transform(win)
                values = {k: round(sample(grid, t, *ll), 4) for k, ll in points.items()}
                if not np.isfinite(list(values.values())).all():
                    raise ValueError("Missing elevation data")
                return values

    def api_grid(dataset, points):
        coords = "|".join(f"{lat:.8f},{lon:.8f}" for lat, lon in points.values())
        url = (
            "https://api.opentopodata.org/v1/"
            + dataset
            + "?"
            + urlencode({"locations": coords, "interpolation": "bilinear"})
        )
        with urlopen(url, timeout=25) as r:
            doc = json.load(r)
        if doc["status"] != "OK" or len(doc["results"]) != len(points):
            raise ValueError("Unexpected elevation response")
        values = {}
        for (k, ll), r in zip(points.items(), doc["results"]):
            assert r["dataset"] == dataset
            np.testing.assert_allclose(
                [r["location"]["lat"], r["location"]["lng"]], ll, rtol=0, atol=1e-6
            )
            values[k] = float(r["elevation"])
        return url, values

    points = json.loads((ROOT / "road_points.json").read_text())["points"]
    urls = sources(*points["junction"])
    values = {}
    for key, url in urls.items():
        values[key] = sample_grid(url, points)
        print(key, values[key]["junction"])
    for key in ["srtm30m", "aster30m"]:
        if key == "aster30m":
            sleep(1.2)  # public service: at most one call per second
        urls[key], values[key] = api_grid(key, points)
        print(key, values[key]["junction"])
    out = {"points": points, "sources": urls, "data": values}
    (ROOT / "terrain.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


def run_transfer_sensitivity():
    """Diagnostic perturbations, not confidence intervals or extra independent trials."""
    from transfer import (
        f,
        other,
        controls,
        root,
        np,
        pd,
        pose,
        road_h,
        altitude,
        map_pose,
        middle,
        nearest,
    )
    from elevation_check import ellipsoid

    def run():
        rows = []
        jitter = np.random.default_rng(0).uniform(
            -10.0, 10.0, (500, len(controls[6:]), 2)
        )
        for name, h in [
            ("relative", pose.relative_altitude_m),
            ("terrain", altitude),
            ("joint_main", road_h),
        ]:
            delta = map_pose(f, h)
            for profile, dem in [("flat", None), *ellipsoid.items()]:
                # Vary the relief relative to the crossing, not the assumed camera height.
                curve = middle(h, delta, dem)
                d = nearest(controls, curve)
                rows.append([name, profile, np.median(d[:6]), np.median(d[6:])])
                if profile == "cop30":
                    dist = np.vstack(
                        [nearest(controls[6:] + noise, curve) for noise in jitter]
                    )
                    print(
                        name,
                        "10px placement sensitivity, median distance p05/p95:",
                        np.percentile(np.median(dist, axis=1), [5, 95]).round(1),
                    )
        out = pd.DataFrame(rows, columns="model relief straight_px bend_px".split())
        out.to_csv(root / "transfer_sensitivity.csv", index=False)
        print(out.round(1).to_string(index=False))

    run()


def run_verify():
    from register import H, M, transform, l2, pd, np, cfg, pose, root

    uv = np.array([[1920.0, 270.0], [1920.0, 1080.0], [1920.0, 1890.0]])
    direct = l2.project_ground_points(
        pd.DataFrame(uv, columns=["bottom_x", "bottom_y"]), cfg, pose
    )
    np.testing.assert_allclose(
        transform(H, uv), direct[["ground_east_m_raw", "ground_north_m_raw"]], atol=1e-4
    )

    def jac(h, u):
        return (h[:2, :2] - np.outer(transform(h, [u])[0], h[2, :2])) / (
            h[2, :2] @ u + h[2, 2]
        )

    for u in uv:
        J = jac(H, u)
        step = np.eye(2) * 0.01
        fd = (transform(H, u + step) - transform(H, u - step)).T / 0.02
        np.testing.assert_allclose(fd, J, atol=1e-8)
        K = jac(M @ H, u)
        np.testing.assert_allclose(K.T @ K, J.T @ J, atol=1e-10)
        print(u, np.linalg.norm(J, axis=0))
    d = pd.read_csv(root / "drift.csv")
    d = d[d.frame > 9890]
    print(
        len(d),
        d.patch.nunique(),
        d[["telemetry", "stabilized"]].quantile([0.5, 0.95, 1]),
    )
    print(pd.read_csv(root / "errors.csv")[["telemetry", "roads"]].median())


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "anchor_audit": run_anchor_audit,
        "drift": run_drift,
        "gravity": run_gravity,
        "lens": run_lens,
        "scale_check": run_scale_check,
        "terrain": run_terrain,
        "transfer_sensitivity": run_transfer_sensitivity,
        "verify": run_verify,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
