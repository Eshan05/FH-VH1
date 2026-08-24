"""Size runs: run one study per process; see README for inputs."""


def run_measure():
    from pathlib import Path
    import sys
    import numpy as np, pandas as pd
    from footprint import fit, band

    out = Path(__file__).resolve().parent
    root = out.parent
    repo = root.parents[1]
    sys.path.insert(0, str(repo))
    from video_intelligence import l2

    src = repo / "artifacts/l3/approach30"
    d = pd.read_csv(root / "class-flow/tracks.csv")
    l3 = pd.read_csv(src / "kinematics.csv")
    merged = pd.read_csv(root / "class-flow/merged.csv")
    keys = ["track_id", "source_frame"]
    box = keys + ["x1", "y1", "x2", "y2"]
    boxes = pd.concat(
        [
            l3[~l3.track_id.isin(merged.track_id)],
            merged,
            pd.read_csv(out / "restored.csv"),
        ]
    )[box]
    v = (
        d.merge(boxes, on=keys, how="left", validate="1:1")
        .sort_values(keys)
        .reset_index(drop=True)
    )
    cfg = l2.ProjectionConfig()
    ts = l2.parse_telemetry(repo / "artifacts/l3/verified/intersection.srt", cfg)
    pose = ts.iloc[(ts.time_seconds - l3.time_seconds.min()).abs().argmin()]
    mat = {
        int(row[0]): row[1:].reshape(3, 3)
        for row in np.loadtxt(
            repo
            / "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt",
            delimiter=",",
        )
    }
    mat.setdefault(int(l3.source_frame.min()), np.eye(3))
    m = np.stack([mat[f] for f in v.source_frame])

    def project(dx, dy):
        uv = np.c_[v.center_x + dx, v.center_y + dy, np.ones(len(v))]
        z = np.einsum("ijk,ik->ij", m, uv)
        p = pd.DataFrame(z[:, :2] / z[:, 2, None], columns=["bottom_x", "bottom_y"])
        return l2.project_ground_points(p, cfg, pose)[
            ["ground_east_m_raw", "ground_north_m_raw"]
        ].to_numpy()

    xy = project(0, 0)
    J = np.linalg.inv(np.stack([project(1, 0) - xy, project(0, 1) - xy], axis=2))
    v[["e", "n"]] = xy
    pos = v.groupby("path_id")[["e", "n"]]
    delta = (pos.shift(-3) - pos.shift(3)).to_numpy()
    dist = np.linalg.norm(delta, axis=1)
    heading = delta / np.maximum(dist[:, None], 1e-6)
    ok = (
        (dist >= 2)
        & (v.x1 > 0)
        & (v.y1 > 0)
        & (v.x2 < cfg.frame_width - 1)
        & (v.y2 < cfg.frame_height - 1)
    )
    extents = np.c_[v.x2 - v.x1, v.y2 - v.y1]
    v["span"] = np.linalg.norm(extents, axis=1) / np.sqrt(abs(np.linalg.det(J)))
    v.loc[
        (v.x1 <= 1)
        | (v.y1 <= 1)
        | (v.x2 >= cfg.frame_width - 2)
        | (v.y2 >= cfg.frame_height - 2),
        "span",
    ] = np.nan
    spans = v.groupby("track_id").span.agg(["median", "count"])
    on_road = v.state.isin(["corridor", "junction", "branch"])
    controls = v[
        on_road & v.class_name.eq("car") & v.class_status.eq("unchanged")
    ].track_id.unique()
    pool = spans.loc[spans.index.isin(controls) & spans["count"].ge(10), "median"]
    anchor = pool.median() if len(pool) >= 5 else np.nan
    print("anchor", anchor)
    rows = []
    for tid, g in v.groupby("track_id"):
        cls = g.class_name.iloc[0]
        ratio = spans.loc[tid, "median"] / anchor
        i = g.index[ok[g.index]]
        r = dict(
            track_id=tid,
            class_name=cls,
            support=len(i),
            size="unknown",
            basis="insufficient",
        )
        if not on_road.loc[g.index].any():
            r["basis"] = "outside network"
        elif spans.loc[tid, "count"] >= 6 and np.isfinite(ratio):
            r.update(size=band(ratio), basis="relative span")
        elif cls == "motorcycle":
            r.update(size="small", basis="type only")
        if (
            len(i) >= 6
            and r["basis"] == "relative span"
            and cls not in ("tricycle", "motorcycle")
        ):
            heights = (1.8, 3.6) if cls in ("truck", "bus") else (1.2, 2.2)
            r.update(
                fit(
                    extents[i],
                    J[i],
                    heading[i],
                    xy[i] / pose.relative_altitude_m,
                    heights,
                )
            )
        rows.append(r)
        r["relative_span"] = ratio
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "vehicles.csv", index=False)
    tracks = d.merge(summary, on=["track_id", "class_name"], validate="m:1")
    tracks.to_csv(out / "tracks.csv", index=False)
    # Keep non-L4 observations separate: a person label can also be a rider.
    extra = l3[l3.class_name.isin(["person", "bicycle"])].copy()
    extra["size"] = extra.class_name.map({"person": "pedestrian", "bicycle": "small"})
    extra["basis"] = "type only"
    extra[keys + ["center_x", "center_y", "class_name", "size", "basis"]].to_csv(
        out / "non_l4.csv", index=False
    )
    road = tracks[tracks.state.isin(["corridor", "junction", "branch"])]
    counts = road.groupby(["source_frame", "size"]).size().unstack(fill_value=0)
    counts.to_csv(out / "traffic.csv")
    print(pd.crosstab(summary.class_name, summary["size"]))
    print("Metric candidates", summary.length_m.notna().sum())
    print(pd.crosstab(summary.class_name, summary.basis))
    print(summary.groupby("class_name").relative_span.describe().round(2))
    print(
        summary[
            summary.track_id.isin(
                [35, 80, 82, 121, 136, 149, 314, 328, 100, 123, 131, 367, 64]
            )
        ]
        .round(2)
        .to_string(index=False)
    )


def run_restore():
    """Recover only exact-centre matches from archived original-scale proposals."""
    from pathlib import Path
    import json, numpy as np, pandas as pd

    out = Path(__file__).resolve().parent
    root = out.parent
    tracks = pd.read_csv(root / "class-flow/tracks.csv")
    riders = tracks[tracks.class_name == "motorcycle"]
    rows = []

    def match(f, boxes):
        if not boxes:
            return
        xy = np.array(boxes)
        centers = (xy[:, :2] + xy[:, 2:]) / 2
        for p in riders[riders.source_frame == f].itertuples():
            found = np.flatnonzero(
                np.linalg.norm(centers - [p.center_x, p.center_y], axis=1) < 0.01
            )
            if len(found) == 1:
                rows.append([p.track_id, f, *xy[found[0]]])

    for file in (root.parent / "tracking/merge/Intersection330").glob("*.json"):
        d = json.loads(file.read_text())
        match(
            d["source"],
            [
                np.array(b) + [x, y, x, y]
                for x, y, boxes, scores, labels in d["raw"]
                for b, c in zip(boxes, labels)
                if c == 3
            ],
        )
    for file in (root / "small").glob("[0-9]*.json"):
        match(
            int(file.stem),
            [
                box
                for _, s, c, q, *box in json.loads(file.read_text())
                if s == 1280 and c == "motorcycle" and q > 0.15
            ],
        )
    d = pd.DataFrame(rows, columns=["track_id", "source_frame", "x1", "y1", "x2", "y2"])
    assert not d.duplicated(["track_id", "source_frame"]).any()
    print(len(d), d.track_id.nunique())
    d.to_csv(out / "restored.csv", index=False)


def run_verify():
    from pathlib import Path
    import numpy as np, pandas as pd
    from footprint import fit, band

    out = Path(__file__).resolve().parent
    d = pd.read_csv(out / "tracks.csv", low_memory=False)
    base = pd.read_csv(out.parent / "class-flow/tracks.csv")
    pd.testing.assert_frame_equal(base, d[base.columns])
    assert d.groupby("track_id")["size"].nunique().max() == 1
    assert d.length_m.notna().equals(d.width_m.notna())
    g = d[d.state.isin(["corridor", "junction", "branch"])]
    counts = pd.read_csv(out / "traffic.csv", index_col=0)
    assert np.array_equal(counts.sum(axis=1), g.groupby("source_frame").size())
    print(
        len(d),
        len(counts),
        g.groupby("basis").track_id.nunique().to_dict(),
        g.groupby("size").track_id.nunique().to_dict(),
    )
    # Known cuboids with different camera scales, anisotropy and headings.
    t = np.linspace(0.1, 1.5, 18)
    u = np.c_[np.cos(t), np.sin(t)]
    side = u[:, ::-1] * [-1, 1]
    z = np.tile([0.15, 0.42], (len(u), 1))
    for scale in [8, 20, 45]:
        j = np.tile([[scale, 0.1 * scale], [0, 0.8 * scale]], (len(u), 1, 1))
        for length, width in [(4.5, 1.8), (9, 2.4)]:
            ext = np.abs(j @ np.stack([u, side, z], axis=2)) @ [length, width, 1.6]
            r = fit(ext, j, u, z, (1.3, 1.9))
            assert np.allclose(
                [r["length_m"], r["width_m"]], [length, width], atol=0.01
            )
    assert band(np.nan) == "unknown"
    assert np.isnan(fit(ext, j, np.tile([1, 1], (len(u), 1)), z, (1.3, 1.9))["width_m"])
    print("Projection checks passed")


def run_video():
    import cv2, numpy as np, pandas as pd, subprocess
    from pathlib import Path

    out = Path(__file__).resolve().parent
    cap = cv2.VideoCapture(
        str(out.parents[2] / "artifacts/originals/Intersection_Merged.MP4")
    )
    d = pd.read_csv(out / "tracks.csv", low_memory=False)
    d = d[d.state.isin(["corridor", "junction", "branch"])]
    colors = {
        "small": (210, 232, 60),
        "medium": (55, 199, 251),
        "large": (168, 81, 255),
        "unknown": (210, 210, 210),
    }
    ink = (25, 20, 16)

    def text(a, x, y, s, c=(240, 240, 240)):
        cv2.putText(a, s, (x, y), 0, 0.8, c, 2, 16)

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
            "1600x768",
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
            str(out / "size.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in [9890, 10580]:
            cap.set(1, start)
            for i in range(25):
                if i:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                f = start + 6 * i
                a = np.full((768, 1600, 3), ink, np.uint8)
                a[64:704, :1280] = cv2.resize(
                    im, (1280, 720), interpolation=cv2.INTER_AREA
                )[40:680]
                v = a[64:704, :1280]
                g = d[d.source_frame == f]
                for p in g.itertuples():
                    pos = round(p.center_x / 3), round(p.center_y / 3) - 40
                    hollow = p.basis == "type only"
                    cv2.circle(v, pos, 9, ink, 5 if hollow else -1, 16)
                    cv2.circle(v, pos, 8, colors[p.size], 2 if hollow else -1, 16)
                text(a, 25, 42, "BANER ROAD    /    Relative vehicle size")
                text(a, 1308, 42, f"{f * 1001 / 30000:.1f} seconds")
                text(a, 1308, 150, "On road now")
                for j, (key, c) in enumerate(colors.items()):
                    text(a, 1308, 230 + j * 66, key.title(), c)
                    text(a, 1520, 230 + j * 66, str(sum(g["size"] == key)), c)
                text(a, 1308, 545, "Hollow markers")
                text(a, 1308, 587, "use type only")
                text(
                    a,
                    25,
                    746,
                    "Relative to typical car span    /    Road network only    /    Not a unique vehicle count",
                )
                ff.stdin.write(a.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "measure": run_measure,
        "restore": run_restore,
        "verify": run_verify,
        "video": run_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
