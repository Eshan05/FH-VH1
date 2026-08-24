"""Reference runs: run one study per process; see README for inputs."""


def run_crossing():
    """Post-score review of a count agreement that hides an unmatched turn."""
    from collect import root
    from approach_views import images, repo
    import cv2, numpy as np, pandas as pd, subprocess

    cv2.setNumThreads(2)
    k = pd.read_csv(root / "run/tracks.csv")
    k = k[k["clip"].eq(275)]
    out = root / "crossing-gap.mp4"
    ids = {
        97: ("Ambulance", (75, 180, 255)),
        20: ("Car 1", (172, 236, 92)),
        238: ("Car 2", (245, 193, 96)),
    }
    with subprocess.Popen(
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
            "1200x680",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for f, a in images(range(8242, 8850, 6)):
            pic = np.full((680, 1200, 3), (25, 23, 20), np.uint8)
            pic[65:595] = cv2.resize(
                a[580:1640, 800:3200], (1200, 530), interpolation=cv2.INTER_AREA
            )

            def label(t, x, y, c=(238, 241, 243), size=0.66):
                cv2.putText(pic, t, (x, y), 0, size, c, 2, 16)

            label(
                "SE to NW    /    Three visible passages, two counted",
                22,
                42,
                size=0.82,
            )
            label("Frame " + str(f), 1000, 42)
            gap = False
            for i, (tid, (name, color)) in enumerate(ids.items()):
                z = k[k.track_id.eq(tid)]
                row = z[z.source_frame.eq(f)]
                if not len(row):
                    if tid == 97 and z.source_frame.min() < f < z.source_frame.max():
                        label("No observation", 22, 646, (94, 85, 255))
                        gap = True
                    continue
                p = row.iloc[0]
                u, v = round(p.x / 2 - 400), round(p.y / 2 - 290) + 65
                if 0 < u < 1200 and 65 < v < 595:
                    cv2.circle(pic, (u, v), 34, (20, 20, 20), 5, 16)
                    cv2.circle(pic, (u, v), 34, color, 3, 16)
                    label(name + " #" + str(tid), 22 + 260 * i, 646, color)
            if gap:
                label("Gap held for review", 854, 646, (94, 85, 255))
            for _ in range(30 if gap else 6):
                proc.stdin.write(pic.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encode failed")


def run_diagnose():
    from score import run, root, picks, cut, names, pairs, iou
    from junction_evidence import collapse
    from junction_evidence import alignment
    from approach_views import S, T, transform
    from reference import offset
    from collect import clips
    import pandas as pd, numpy as np

    mats = alignment(run)
    rows = []
    for start, f, r, gt in picks():
        if start == 5700:
            continue
        boxes = np.asarray([p[2] for p in gt])
        a = np.load(run / f"{f}.npy")
        raw = cut(a, r)
        d = cut(collapse(a)[0], r)
        clip = next(c for c, frames in clips.items() if f in frames)
        tr = pd.read_csv(run / f"input-{clip}.csv")
        tr = tr[tr.source_frame == f].reset_index(drop=True)
        xy = transform(
            np.linalg.inv(S @ T @ mats[f]), tr[["x", "y"]].values
        ) / 2 - offset(r)
        delta = np.linalg.norm(
            xy[None, :, :] - (boxes[:, :2] + boxes[:, 2:])[:, None] / 2, axis=-1
        )
        limit = np.minimum(12, (boxes[:, 2] - boxes[:, 0]) * 0.45)
        assigned = dict(pairs(np.maximum(1 - delta / (2 * limit[:, None]), 0)))
        for mode, pred in [("raw", raw), ("collapsed", d)]:
            sim = iou(boxes, pred[:, :4])
            ref = np.array([v[1] for v in gt])
            result = np.array([names[int(v)] for v in pred[:, 5]])
            matches = pairs(sim * (ref[:, None] == result[None, :]))
            for cls in set(ref) | set(result):
                rows.append(
                    [
                        mode,
                        cls,
                        np.count_nonzero(ref == cls),
                        np.count_nonzero(result == cls),
                        sum(ref[i] == cls for i, _ in matches),
                    ]
                )
        for i, (_, cls, _, _) in enumerate(gt):
            rows.append(["centre", cls, 1, 0, int(i in assigned)])
    summary = (
        pd.DataFrame(rows, columns="mode cls truth predictions hit".split())
        .groupby(["mode", "cls"])
        .sum()
    )
    print(summary)
    summary.to_csv(root / "diagnosis.csv")


def run_expand():
    from score import root, tracker_boxes, l4_boxes, evaluate, hashlib
    from reference import picks, sets
    from extension import extra
    from functools import partial
    import torch

    assert (
        hashlib.sha256((root / "extension.py").read_bytes()).hexdigest()
        == "810f01655c7cbfc40408083d6b5142d2ba18ac12268b7a94fd978cad8929a659"
    )
    torch.set_num_threads(2)
    expanded = {**sets, **extra}
    pred = tracker_boxes(partial(picks, expanded))
    l4 = l4_boxes(pred)
    for name, rows in [("added", extra), ("expanded", expanded)]:
        dest = root / name
        dest.mkdir(exist_ok=True)
        samples = partial(picks, rows)
        print(
            name,
            len([f for s, f, r, g in samples() if s != 5700]),
            len({(s, t) for s, f, r, g in samples() if s != 5700 for t, *_ in g}),
        )
        evaluate(pred, "", samples, dest)
        evaluate(l4, "l4-", samples, dest)


def run_export_reference():
    import csv
    import subprocess
    from pathlib import Path
    import cv2
    from reference import picks, sets, offset
    from extension import extra

    root = Path(__file__).resolve().parent
    dst = root / "expanded"
    dst.mkdir(exist_ok=True)
    samples = [row for row in picks({**sets, **extra}) if row[0] != 5700]
    with (dst / "reference.csv").open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow(
            "split,source_frame,region,track_uid,class_name,x1,y1,x2,y2".split(",")
        )
        for start, frame, region, boxes in samples:
            for tag, name, box, lane in boxes:
                coords = [
                    round(2 * (v + offset(region)[i % 2])) for i, v in enumerate(box)
                ]
                out.writerow(
                    [
                        "added" if start in extra else "pilot",
                        frame,
                        region,
                        f"{start}:{tag}",
                        name,
                        *coords,
                    ]
                )

    cap = cv2.VideoCapture(
        str(root.parents[2] / "artifacts/originals/Intersection_Merged.MP4")
    )
    assert (cap.get(3), cap.get(4)) == (3840, 2160)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x720",
        "-r",
        "2",
        "-i",
        "-",
        "-r",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst / "reference.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for start, frame, region, boxes in picks(extra):
            cap.set(1, frame)
            ok, raw = cap.read()
            assert ok
            x, y = (155, 48) if region == "R" else (190, 0)
            img = raw[2 * y : 2 * y + 640, 2400 + 2 * x : 2400 + 2 * x + 960].copy()
            img = cv2.copyMakeBorder(
                img, 80, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 24, 21)
            )
            cv2.putText(
                img,
                f"Reference   /   {region}   /   frame {frame}",
                (22, 32),
                0,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                img,
                "Sampled stills     C  car     M  motorcycle     T  tricycle     /     local IDs",
                (22, 62),
                0,
                0.56,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            for tag, name, box, _ in boxes:
                a, b, c, d = [
                    round(2 * (v - (x if i % 2 == 0 else y - 40)))
                    for i, v in enumerate(box)
                ]
                color = {
                    "car": (145, 255, 140),
                    "motorcycle": (255, 230, 95),
                    "tricycle": (60, 200, 255),
                }[name]
                cv2.rectangle(img, (a, b), (c, d), color, 2)
                k = d + 19 if name == "tricycle" else b - 6
                cv2.rectangle(img, (a, k - 15), (a + 29, k + 3), color, -1)
                cv2.putText(
                    img,
                    name[0].upper() + str(tag),
                    (a + 2, k),
                    0,
                    0.5,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    cap.release()


def run_film():
    """Hold only annotated instants; no moving or interpolated reference boxes."""
    import cv2, subprocess
    import numpy as np, pandas as pd
    from collect import root
    from approach_views import repo, S, transform
    from playback_review import matrices
    from network_base import geometry
    from road_metrics import subsection
    from blind import queues
    from reference import offset

    cv2.setNumThreads(2)
    log = pd.read_csv(root / "detections.csv")
    mixed = pd.read_csv(root.parent / "network-pass/330/map/queues.csv")
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    mats = matrices()
    mint, red, gold, white = (
        (165, 232, 98),
        (102, 88, 255),
        (40, 199, 255),
        (237, 240, 243),
    )

    def text(a, msg, x, y, c=white, size=0.7):
        cv2.putText(a, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, 2, 16)

    def board(img, title, f, subtitle, note):
        a = np.full((720, 1280, 3), (23, 21, 20), np.uint8)
        text(a, title, 40, 47, white, 0.89)
        text(a, "Frame " + str(f), 1035, 47)
        text(a, subtitle, 40, 86, mint, 0.61)
        h, w = img.shape[:2]
        scale = min(1200 / w, 522 / h)
        resized = cv2.resize(
            img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
        h, w = resized.shape[:2]
        x = (1280 - w) // 2
        a[108 : 108 + h, x : x + w] = resized
        text(a, note, 40, 680, white, 0.61)
        return a.tobytes()

    output = root / "failure-review.mp4"
    with subprocess.Popen(
        [
            "ffmpeg",
            "-n",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    ) as proc:

        def send(pic, n):
            for _ in range(n):
                proc.stdin.write(pic)

        for start, g in log[log.start != 5700].groupby("start"):
            r = g.region.iloc[0]
            x, y = offset(r)
            cap.set(1, int(start))
            for f in range(int(start), int(g.frame.max()) + 1):
                ok, a = cap.read()
                if not ok:
                    raise EOFError(f)
                a = a[
                    y * 2 : y * 2 + 830, x * 2 : x * 2 + (1120 if r == "L" else 1440)
                ].copy()
                z = g[g.frame == f]
                for p in z.itertuples():
                    c = {"miss": red, "extra": gold, "hit": mint}[p.result]
                    l, t, u, v = np.rint(np.array([p.x1, p.y1, p.x2, p.y2]) * 2).astype(
                        int
                    )
                    cv2.rectangle(a, (l, t), (u, v), c, 3, 16)
                send(
                    board(
                        a,
                        "Detection review    /    " + str(start),
                        f,
                        "Green: matched reference     Red: missed reference     Amber: unmatched prediction",
                        "Same class, IoU >= 0.50. Red + amber may be a class or box mismatch."
                        if len(z)
                        else "Unlabelled source frames",
                    ),
                    40 if len(z) else 2,
                )
        cap.set(1, 11900)
        for f in range(11900, 11961):
            ok, a = cap.read()
            if not ok:
                raise EOFError(f)
            a = a[:1040, 2200:].copy()
            for (frame, side), pts in queues.items():
                if frame == f:
                    line = (np.array(pts) + [100, 0]) * 2
                    cv2.line(a, *line, mint, 6, 16)
                    for p in line:
                        cv2.circle(a, p, 10, mint, -1)
            for g in mixed[mixed.source_frame.eq(f)].itertuples():
                supported = pd.notna(g.visible_m)
                t, h = (
                    (g.body_tail_m, g.body_head_m)
                    if supported
                    else (g.tail_m, g.head_m)
                )
                xy = transform(
                    np.linalg.inv(mats[f]) @ S,
                    subsection(geometry()[g.band].axis, t, h),
                ) - [2200, 0]
                cv2.polylines(
                    a, [np.int32(xy)], False, gold if supported else red, 5, 16
                )
            marked = (f, "outer") in queues
            send(
                board(
                    a,
                    "Queue extent    /    previously seen footage",
                    f,
                    "Green: visual reference     Amber: model visible ends     Red: model centres only",
                    "Visual extent in pixels, not physical length. No joining separate groups.",
                ),
                65 if marked else 2,
            )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encode failed")
    cap.release()


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "crossing": run_crossing,
        "diagnose": run_diagnose,
        "expand": run_expand,
        "export_reference": run_export_reference,
        "film": run_film,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
