"""Gap runs: run one study per process; see README for inputs."""


def run_gap_eval():
    from pathlib import Path
    import json
    import pandas as pd
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from gap_join import join

    marks = json.loads(Path("hold/marks.json").read_text())
    marks["Fresh"] = json.loads(Path("gap/marks.json").read_text())
    for name, refs in marks.items():
        out = Path("gap") / name
        out.mkdir(exist_ok=True, parents=True)
        src = out if name == "Fresh" else Path("hold") / name
        d = pd.read_csv(src / "motion.csv")
        z, pairs = join(d)
        z.to_csv(out / "joined.csv", index=False)
        pairs.to_csv(out / "joins.csv", index=False)
        print(name, len(pairs), pairs.round(1).values.tolist()[:12])
        rows = []
        for j in range(5):
            labels = [k for k, v in refs.items() if v[j]]
            g = d[d.frame == 36 * j]
            pts = np.array([refs[k][j] for k in labels])
            dist = np.linalg.norm(pts[:, None] - g[["x", "y"]].to_numpy()[None], axis=2)
            r = 7 if name == "Multi_Road" else 13
            match = dict(zip(*linear_sum_assignment(np.where(dist <= r, dist, 1e5))))
            for a, key in enumerate(labels):
                ix = (
                    g.index[match[a]] if a in match and dist[a, match[a]] <= r else None
                )
                rows.append(
                    [
                        key,
                        j * 6,
                        d.at[ix, "id"] if ix is not None else 0,
                        z.at[ix, "id"] if ix is not None else 0,
                    ]
                )
        audit = pd.DataFrame(rows, columns=["target", "step", "old", "new"])
        audit.to_csv(out / "audit.csv", index=False)
        print("hits", sum(audit.new > 0), len(audit))
        for col in ["old", "new"]:
            hits = audit[audit[col] > 0]
            print(
                col,
                "fragmented",
                sum(hits.groupby("target")[col].nunique() > 1),
                "shared",
                sum(hits.groupby(col).target.nunique() > 1),
            )
        if name != "Intersection":
            print(
                audit.pivot(index="target", columns="step", values="new")
                .fillna(-1)
                .astype(int)
            )


def run_gap_frames():
    from pathlib import Path
    import cv2, json

    for name in ["Intersection"]:
        out = Path("gap/Fresh")
        out.mkdir(exist_ok=True, parents=True)
        cap = cv2.VideoCapture(f"../../artifacts/originals/{name}_Merged.MP4")
        for i, file in enumerate(
            sorted((Path("../tracking/merge") / (name + "120")).glob("*.json"))[25:50]
        ):
            f = json.loads(file.read_text())["source"]
            if i == 0:
                cap.set(1, f)
            else:
                for _ in range(5):
                    assert cap.grab()
            assert round(cap.get(1)) == f
            ok, im = cap.read()
            assert ok
            cv2.imwrite(
                str(out / f"{i}.jpg"),
                cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA),
                [1, 95],
            )
            if i == 12:
                cv2.imwrite(
                    str(out / "mid.jpg"),
                    cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA),
                )
        cap.release()

    import numpy as np

    cv2.imwrite(
        "gap/frames.jpg",
        np.vstack(
            [
                cv2.imread(f"gap/Fresh/{i}.jpg")[385:715, 700:1270]
                for i in range(0, 25, 6)
            ]
        ),
    )


def run_gap_inputs():
    import sys, json
    from pathlib import Path
    import numpy as np, pandas as pd
    from motion_rule import link

    sys.path.insert(0, str(Path.cwd().parents[1]))
    from video_intelligence import l1
    from scipy.optimize import linear_sum_assignment

    frame = np.zeros((2160, 3840, 3), np.uint8)

    class Replay(l1.RoadUserDetector):
        def __init__(self):
            self.nms_iou = 0.5
            self.max_detections = 800
            self._roi_mask_key = None

        def _infer(self, im):
            x, y, b, s, c = next(self.it)
            assert im.ctypes.data - frame.ctypes.data == y * frame.strides[0] + 3 * x
            return l1.DetectionSet(
                np.array(b, np.float32).reshape(-1, 4),
                np.array(s, np.float32),
                np.array(c, np.int32),
            )

    for name, start in [("Multi_Road", 0), ("Intersection", 25)]:
        out = Path("gap") / ("Fresh" if start else name)
        out.mkdir(exist_ok=True, parents=True)
        net = Replay()
        polygons = l1.load_roi_polygons(
            "../../configs/l1_rois.json", name + "_Merged.MP4", 3840, 2160
        )
        raw = {}
        ox, oy = (700, 385) if start else (800, 715)
        for i, p in enumerate(
            sorted((Path("../tracking/merge") / (name + "120")).glob("*.json"))[
                start : start + 25
            ]
        ):
            net.it = iter(json.loads(p.read_text())["raw"])
            d = net.detect(frame, "tiled", 1280, 0.2, "ownership", polygons)
            raw[i * 6] = np.array(
                [
                    [(a + u) / 2, (b + v) / 2, q]
                    for (a, b, u, v), q, c in zip(d.boxes, d.scores, d.classes)
                    if c == 3 and q > 0.15
                ]
            )
        np.savez(out / "raw.npz", **{str(f): v for f, v in raw.items()})
        if start:
            d = link(raw)
            d.x = d.x / 2 - ox
            d.y = d.y / 2 - oy
            d.to_csv(out / "motion.csv", index=False)
        else:
            for f in [48, 54, 60, 90, 96, 102, 108]:
                xy = raw[f][:, :2] / 2 - [ox, oy]
                print(
                    f,
                    xy[
                        (xy[:, 0] > 90)
                        & (xy[:, 0] < 210)
                        & (xy[:, 1] > 0)
                        & (xy[:, 1] < 100)
                    ]
                    .round(1)
                    .tolist(),
                )


def run_gap_stress():
    from gap_join import join
    import pandas as pd
    from pathlib import Path

    out = Path("gap/Fresh")
    d = pd.read_csv(out / "motion.csv")
    audit = pd.read_csv(out / "audit.csv")
    rows = []
    for target, g in audit.groupby("target"):
        assert g.old.nunique() == 1 and g.old.iloc[0] > 0
        tid = g.old.iloc[0]
        t = d[d.id == tid]
        for missing in (1, 2):
            mid = (len(t) - missing) // 2
            if mid < 3:
                continue
            cut = d.drop(t.index[mid : mid + missing]).copy()
            replacement = d.id.max() + 1
            cut.loc[t.index[mid + missing :], "id"] = replacement
            result, pairs = join(cut)
            a = result.loc[t.index[0], "id"]
            b = result.loc[t.index[-1], "id"]
            other = not set(cut.loc[result.id.isin([a, b]), "id"]).issubset(
                {tid, replacement}
            )
            rows.append([target, missing, a == b, other])
    stress = pd.DataFrame(
        rows, columns=["target", "hidden", "recovered", "other_id_in_chain"]
    )
    stress.to_csv(out / "stress.csv", index=False)
    print(stress.to_string(index=False))
    # Reject competing continuations, excessive gaps and opposite directions.
    for paths in [[(4, 20, 5), (4, 21, 5)], [(6, 30, 5)], [(4, 20, -5)]]:
        sample = pd.DataFrame(
            [
                (6 * (start + k), i, x + k * v, 0)
                for i, (start, x, v) in enumerate([(0, 0, 5)] + paths)
                for k in range(3)
            ],
            columns=["frame", "id", "x", "y"],
        )
        assert join(sample)[1].empty


def run_gap_video():
    from pathlib import Path
    import cv2, subprocess
    import numpy as np, pandas as pd

    ink = (23, 20, 18)

    def label(im, s, x, y, c=(245, 245, 245)):
        cv2.putText(im, s, (x, y), 0, 0.78, c, 2, 16)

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
            "1440x652",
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
            "gap/replay.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for name, cx, cy, title in [
            ("Multi_Road", 953, 800, "Distant road"),
            ("Intersection", 1304, 437, "Behind the sign"),
            ("Fresh", 1640, 137, "Passing the pole"),
        ]:
            out = Path("gap") / name
            src = out if name == "Fresh" else Path("hold") / name
            offset = np.array([800, 715] if name == "Multi_Road" else [700, 385])
            d = pd.read_csv(src / "motion.csv")
            z = pd.read_csv(out / "joined.csv")
            pairs = pd.read_csv(out / "joins.csv")
            selected = pairs[pairs.before.isin([5, 12, 29, 27])]
            active = d.id.isin(set(selected.before) | set(selected.after))
            for i in range(25):
                im = cv2.imread(str(src / f"{i}.jpg"))
                crop = cv2.resize(
                    im[cy - 130 : cy + 130, cx - 180 : cx + 180],
                    (720, 520),
                    interpolation=cv2.INTER_CUBIC,
                )
                a = np.full((652, 1440, 3), ink, np.uint8)
                for j, t in enumerate([d, z]):
                    color = (50, 192, 255) if not j else (197, 239, 62)
                    label(a, ["Before", "Reconnected"][j], 22 + 720 * j, 42, color)
                    v = a[65:585, j * 720 : j * 720 + 720]
                    v[:] = crop
                    for p in t[active & t.frame.eq(i * 6)].itertuples():
                        x, y = np.rint(
                            (offset + [p.x, p.y] - [cx - 180, cy - 130]) * 2
                        ).astype(int)
                        if not (0 <= x < 720 and 0 <= y < 520):
                            continue
                        for col, w in [(ink, 6), (color, 2)]:
                            cv2.circle(v, (x, y), 22, col, w, 16)
                            cv2.putText(
                                v,
                                str(p.id),
                                (min(667, x + 23), max(26, y - 16)),
                                0,
                                0.84,
                                col,
                                w,
                                16,
                            )
                a[65:585, 718:722] = ink
                label(a, title, 22, 628)
                label(a, "Selected riders only   /   No filled frames", 833, 628)
                ff.stdin.write(a.tobytes())
    finally:
        ff.stdin.close()
        assert ff.wait() == 0


def run_gap_view():
    from pathlib import Path
    import cv2, numpy as np, pandas as pd

    rows = []
    for name in ["Multi_Road", "Intersection", "Fresh"]:
        out = Path("gap") / name
        src = out if name == "Fresh" else Path("hold") / name
        offset = np.array([800, 715] if name == "Multi_Road" else [700, 385])
        d = pd.read_csv(src / "motion.csv")
        for p in pd.read_csv(out / "joins.csv").itertuples():
            a = d[d.id == p.before].iloc[-1]
            b = d[d.id == p.after].iloc[0]
            center = np.rint(offset + [(a.x + b.x) / 2, (a.y + b.y) / 2]).astype(int)
            row = []
            print(name, p.before, p.after, int(a.frame / 6), int(b.frame / 6), center)
            for i in range(int(a.frame / 6) - 1, int(a.frame / 6) + 5):
                im = cv2.imread(str(src / f"{min(i, 24)}.jpg"))
                patch = cv2.getRectSubPix(im, (140, 100), tuple(map(float, center)))
                patch = cv2.resize(patch, (210, 150))
                g = d[(d.frame == i * 6) & d.id.isin([p.before, p.after])]
                for pt in g.itertuples():
                    xy = np.rint(
                        (offset + [pt.x, pt.y] - center + [70, 50]) * 1.5
                    ).astype(int)
                    cv2.circle(patch, xy, 17, (30, 240, 240), 1, 16)
                row.append(patch)
            rows.append(np.hstack(row))
    cv2.imwrite("gap/joins.jpg", np.vstack(rows))


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "gap_eval": run_gap_eval,
        "gap_frames": run_gap_frames,
        "gap_inputs": run_gap_inputs,
        "gap_stress": run_gap_stress,
        "gap_video": run_gap_video,
        "gap_view": run_gap_view,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
