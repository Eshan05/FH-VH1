"""Marking runs: run one study per process; see README for inputs."""


def run_check_paint():
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parent
    raw = pd.read_csv(root.parents[1] / "artifacts/l3/approach30/kinematics.csv")
    raw = raw[
        raw.kinematics_valid & raw.class_name.isin(["car", "van", "truck", "bus"])
    ]
    rows = []
    for frame, labels in json.loads((root / "lane_checks.json").read_text()).items():
        group = raw[raw.source_frame == int(frame)]
        used = set()
        for label, points in labels.items():
            for x, y in points:
                dist = np.hypot(
                    (group.center_x - 2400) * 0.8 - x, group.center_y * 0.8 - y
                )
                i = dist.idxmin()
                tid = int(group.loc[i, "track_id"]) if dist[i] <= 28 else None
                if tid is not None:
                    assert tid not in used
                    used.add(tid)
                rows.append((int(frame), x, y, label, tid, round(dist[i], 2)))
    audit = pd.DataFrame(
        rows, columns=["source_frame", "x", "y", "expected", "track_id", "distance"]
    )
    print("matched", audit.track_id.count(), len(audit))
    for name in ["flow", "paint-flow", "margin-flow"]:
        data = pd.read_csv(root / name / "tracks.csv").sort_values(
            ["track_id", "source_frame"]
        )
        idx = ["source_frame", "track_id"]
        audit = audit.merge(
            data[idx + ["lane"]].rename(columns={"lane": name}),
            on=idx,
            how="left",
            validate="m:1",
        )
        status = np.where(
            audit[name].isna(),
            "unknown",
            np.where(audit.expected == audit[name], "correct", "wrong"),
        )
        prev = data.shift()
        flips = (
            data.track_id.eq(prev.track_id)
            & data.source_frame.sub(prev.source_frame).eq(6)
            & data.lane.notna()
            & prev.lane.notna()
            & data.lane.ne(prev.lane)
        )
        print(name, data.lane.count(), "assigned,", flips.sum(), "direct switches")
        print(pd.crosstab(audit.source_frame, status, margins=True))
        print(audit[status == "wrong"].to_string(index=False))
    audit.to_csv(root / "margin-flow/checks.csv", index=False)
    print(pd.crosstab(data.link, data.position))
    print(
        audit[audit["paint-flow"].notna() & audit["margin-flow"].isna()].to_string(
            index=False
        )
    )


def run_inspect_edges():
    import sys

    sys.argv.append("--paint")
    from discover import cv2, divider, edges, gx, k, mat, np, pixel, repo, root, split

    dst = root / "cross.png"
    if not dst.exists():
        s, t = np.meshgrid(np.arange(-750, 800), np.arange(-110, 110, 0.5))
        grid = pixel(np.dstack([s, t])) / 0.375
        cap = cv2.VideoCapture(
            str(repo / "artifacts/originals/Intersection_Merged.MP4")
        )
        cap.set(1, 9890)
        samples = []
        for f in range(9890, 10790):
            if (f - 9890) % 30 != 12:
                assert cap.grab()
                continue
            ok, im = cap.read()
            assert ok
            xy = cv2.perspectiveTransform(grid, np.linalg.inv(mat[f])).astype("float32")
            samples.append(
                cv2.cvtColor(
                    cv2.remap(im, xy, None, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY
                )
            )
        cap.release()
        cv2.imwrite(str(dst), np.percentile(samples, 30, axis=0).astype("uint8"))
    for s in [-600, -450, -300, 300, 450, 600]:
        print(
            s,
            "geometry",
            np.round(
                [np.interp(s, gx, v) for v in [edges["W"], divider, split, edges["E"]]],
                1,
            ),
        )
        for d in ["E", "W"]:
            b = k[(k.s - s).abs().lt(50) & k.direction.eq(d) & k.ds.abs().gt(6)]
            print(
                d, sorted(b.groupby("track_id").t.median().round().astype(int).tolist())
            )


def run_margin_review():
    from pathlib import Path
    import pandas as pd
    import numpy as np

    root = Path(__file__).resolve().parent
    out = root / "margin-flow"
    marks = {
        10400: {
            "beyond-edge": [(949, 289), (1139, 152)],
            "median-side": [
                (1012, 144),
                (1093, 94),
                (416, 529),
                (221, 580),
                (264, 621),
            ],
            "outer-side": [(1050, 101), (67, 642)],
        },
        10640: {
            "beyond-edge": [(949, 289), (1139, 152)],
            "median-side": [(839, 245), (1132, 68), (339, 571), (260, 609)],
            "outer-side": [(908, 183), (275, 518)],
        },
    }
    idx = ["source_frame", "track_id"]
    data = pd.read_csv(out / "tracks.csv").merge(
        pd.read_csv(root.parents[1] / "artifacts/l3/approach30/kinematics.csv")[
            idx + ["center_x", "center_y"]
        ],
        on=idx,
        validate="1:1",
    )
    rows = []
    for f, types in marks.items():
        g = data[data.source_frame == f]
        for label, pts in types.items():
            for x, y in pts:
                d = np.hypot(g.center_x / 3 - x, g.center_y / 3 - y)
                p = g.loc[d.idxmin()]
                rows.append(
                    [
                        f,
                        x,
                        y,
                        label,
                        p.position if d.min() < 13 else "unmatched",
                        p.link,
                        p.track_id,
                        round(d.min(), 1),
                    ]
                )
    audit = pd.DataFrame(
        rows,
        columns=["frame", "x", "y", "expected", "actual", "link", "id", "distance"],
    )
    print(audit.to_string(index=False))
    audit.to_csv(out / "positions.csv", index=False)
    print(data[data.position.eq("beyond-edge")].groupby("track_id").size().nlargest(8))


def run_margin_video():
    import sys

    sys.argv.append("--margin")
    from discover import curb, cv2, hi, k, line, lo, mat, np, out, repo, segment
    import subprocess

    colors = {
        "median": (220, 229, 40),
        "outer": (47, 196, 255),
        "edge": (243, 243, 243),
        "beyond-edge": (169, 99, 255),
    }
    ink = (23, 20, 17)

    def text(a, p, t):
        cv2.putText(a, t, p, 0, 0.77, (249, 248, 245), 2, 16)

    def draw(im, f):
        a = np.full((972, 1440, 3), ink, np.uint8)
        v = a[70:880]
        v[:] = cv2.resize(im, (1440, 810), interpolation=cv2.INTER_AREA)
        inv = np.linalg.inv(mat[f])
        for shape, c in [
            (line, (242, 242, 242)),
            (segment(lo, hi, curb), colors["beyond-edge"]),
        ]:
            pts = np.rint(
                cv2.perspectiveTransform(shape[None] / 0.375, inv)[0] * 0.375
            ).astype("int32")
            cv2.polylines(v, [pts], False, ink, 4, 16)
            cv2.polylines(v, [pts], False, c, 2, 16)
        for p in k[k.source_frame.eq(f) & k.position.ne("")].itertuples():
            center = round(p.center_x * 0.375), round(p.center_y * 0.375)
            side = p.position.endswith("-side")
            color = colors[p.position.removesuffix("-side")]
            cv2.circle(v, center, 8, ink, 5 if side else -1, 16)
            cv2.circle(v, center, 7, color, 3 if side else -1, 16)
        text(a, (25, 44), "BANER ROAD    /    Lane and roadside positions")
        text(a, (1230, 44), f"{f * 1001 / 30000:.1f} s")
        for x, (name, c) in zip([34, 260, 448, 642], colors.items()):
            cv2.circle(a, (x, 927), 8, c, -1, 16)
            text(a, (x + 21, 935), name.title())
        text(a, (920, 935), "Hollow = side only, not a lane")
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
            "1440x972",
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
            str(out / "positions.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in [10340, 10580]:
            cap.set(1, start)
            for f in range(start, start + 150, 6):
                if f != start:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                ff.stdin.write(draw(im, f).tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_paint_video():
    import sys
    import subprocess

    sys.argv.append("--paint")
    from discover import cv2, e, hi, k, lo, mat, np, out, pd, repo, root, segment, split

    old = (
        pd.read_csv(root / "flow/tracks.csv", keep_default_na=False)
        .set_index(["source_frame", "track_id"])
        .lane
    )
    boundaries = [segment(370, 668, e[:, :2].mean(1)), segment(lo, hi, split)]
    ink = (24, 20, 17)
    white = (247, 247, 247)
    colors = {"median": (230, 226, 40), "outer": (45, 194, 255), "": (175, 175, 175)}

    def title(img, x, y, text, color=white):
        cv2.putText(img, text, (x, y), 0, 0.79, color, 2, 16)

    def render(f, im):
        a = np.full((704, 1600, 3), ink, np.uint8)
        crop = cv2.resize(
            im[:1000, 2400:3840], (800, 556), interpolation=cv2.INTER_AREA
        )
        sub = k[(k.source_frame == f) & (k.link == "NW-E")]
        for j, name in enumerate(["Trajectory only", "Trajectory + road paint"]):
            left = 800 * j
            view = a[69:625, left : left + 800]
            view[:] = crop
            xy = cv2.perspectiveTransform(
                boundaries[j][None] / 0.375, np.linalg.inv(mat[f])
            )[0]
            pts = np.rint((xy - [2400, 0]) * [800 / 1440, 0.556]).astype("int32")
            cv2.polylines(view, [pts], False, ink, 5, 16)
            cv2.polylines(view, [pts], False, white, 2, 16)
            count = total = 0
            for r in sub.itertuples():
                x, y = (
                    round((r.center_x - 2400) * 800 / 1440),
                    round(r.center_y * 0.556),
                )
                if not (0 <= x < 800 and 0 <= y < 556):
                    continue
                lane = r.lane if j else old[f, r.track_id]
                total += 1
                count += bool(lane)
                cv2.circle(view, (x, y), 9, ink, -1, 16)
                cv2.circle(view, (x, y), 6, colors[lane], -1, 16)
            title(a, left + 24, 44, name)
            title(a, left + 537, 44, f"{count} / {total} labelled")
        a[69:625, 798:802] = ink
        for x, (key, color) in zip([34, 284, 524], colors.items()):
            cv2.circle(a, (x, 665), 8, color, -1, 16)
            title(a, x + 22, 674, key.title() or "Unresolved")
        title(a, 842, 674, "NW approach   /   Eastbound")
        title(a, 1370, 674, f"{f * 1001 / 30000:.1f} s")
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
            "1600x704",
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
            str(out / "comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in (9980, 10280, 10580):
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


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "check_paint": run_check_paint,
        "inspect_edges": run_inspect_edges,
        "margin_review": run_margin_review,
        "margin_video": run_margin_video,
        "paint_video": run_paint_video,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
