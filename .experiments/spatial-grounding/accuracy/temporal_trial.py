"""Repeat the historical waiting and zero-lag trials on identical capture inputs."""

import argparse
import json
from pathlib import Path

# collect registers the sibling calibration directory before its imports.
from collect import clips as windows
from collect import root

# isort: split

from network_queues import CausalLine
from continuity_base import Clip, clips
from junction_evidence import alignment
from network_queues import inputs, table
from network_reports import DEST, primary
from network_queues import Waiting
from queue_trial import cv2, dest, negatives, np, pd, points, repo, subprocess
from scipy.optimize import linear_sum_assignment


def run(feed, zero, identity=False):
    s = CausalLine() if zero else Waiting(1, identity_only=identity)
    out = {}
    for sample in feed:
        row = s.push(*sample)
        if row:
            out[row[0]] = row[1]
    while s.pending:
        f, rows = s.emit()
        out[f] = rows
    return out, s.events


def evaluate(zero, output):
    mode = "causal-line" if zero else "waiting"
    c = next(clips("main"))
    feed = inputs(c)
    result, events = run(feed, zero)
    for cut in (95, 240, 330):
        prefix = feed[:cut]
        for trial in [prefix, prefix + [(f, a.iloc[:0], m) for f, a, m in feed[cut:]]]:
            z, _ = run(trial, zero)
            assert all(
                z[f] == result[f] for f, _, _ in (prefix if zero else prefix[:-4])
            )
    extra = root / "run"
    mats = alignment(extra)
    control = {}
    for i, seq in windows.items():
        control.update(run(inputs(Clip(i, extra, seq, mats)), zero)[0])
    print("negative groups", [(f, len(control[f])) for f in negatives])
    pd.DataFrame(
        events, columns=["frame", "episode", "phase", "band", "tail", "head", "ids"]
    ).to_csv(output / ("zero-episodes.csv" if zero else "episodes.csv"), index=False)
    new = table(result)
    new.to_csv(output / f"{mode}.csv", index=False)
    base = pd.read_csv(DEST / str(primary) / f"map/bounded-{0 if zero else 1}.csv")
    raw = pd.read_csv(c.folder / "tracks.csv")
    marks = json.loads((root / "temporal-marks.json").read_text())
    scores = []

    cases = [(int(f), "outer", v) for f, v in marks.items()]
    if zero:
        assert (new.source_frame == new.available_frame).all()
        interior = json.loads((root / "interior_marks.json").read_text())
        # Preserve the reviewed exclusion used in the original zero-lag audit.
        interior["11804"]["median"].remove([343, 121])
        cases.extend(
            (int(f), side, v) for f, d in interior.items() for side, v in d.items()
        )
    for name, q in [("snapshot", base), (mode, new)]:
        print(name, q.groupby("band").size())
        for frame, side, centres in cases:
            f = int(frame)
            ref = np.array(centres) / 0.3 + [2240, 0]
            g = q[q.source_frame.eq(f) & q.band.eq("NW-E/paint1/" + side)]
            hit = pred = 0
            front = rear = length = np.nan
            if len(g):
                r = g.loc[(g.head_m - g.tail_m).idxmax()]
                ids = list(map(int, r.ids.split()))
                t = raw[raw.source_frame.eq(f) & raw.track_id.isin(ids)]
                if str(f) in marks:
                    t = t[t.class_name.isin(["car", "van", "bus", "truck"])]
                p = t[["x", "y"]].values
                dist = np.linalg.norm(p[:, None] - ref[None, :], axis=2)
                ii, jj = linear_sum_assignment(np.where(dist <= 40, dist, 1e5))
                hit = int((dist[ii, jj] <= 40).sum())
                pred = len(p)
                xy = points(r)[[0, -1]][::-1]
                front, rear = np.linalg.norm(xy - ref[[0, -1]], axis=1)
                length = abs(
                    np.linalg.norm(xy[0] - xy[1]) - np.linalg.norm(ref[0] - ref[-1])
                )
            scores.append(
                [name, f, side, len(g), len(ref), pred, hit, front, rear, length]
            )
    df = pd.DataFrame(
        scores,
        columns=[
            "mode",
            "frame",
            "side",
            "groups",
            "marked",
            "predicted",
            "hit",
            "front",
            "rear",
            "length",
        ],
    )

    if not zero:
        df = df.drop(columns="side")
    df.to_csv(output / f"{mode}-audit.csv", index=False)
    if not zero:
        print(df.round(1).to_string(index=False))
        return
    print(
        df.groupby("mode").agg(
            {
                "hit": "sum",
                "marked": "sum",
                "predicted": "sum",
                "length": ["count", "mean"],
            }
        )
    )
    print(
        df[df.groupby(["frame", "side"]).length.transform("count") == 2]
        .groupby("mode")
        .length.mean()
    )


def video(zero, output):
    folder = DEST / str(primary) / "map"
    base = pd.read_csv(folder / f"bounded-{0 if zero else 1}.csv")
    if zero:
        ranges = [(9944, 10088), (10508, 10616), (11216, 11360), (11738, 11894)]
        labels = ["Causal baseline", "Causal platoon trial"]
        legend = "NW inbound    /    green: observed centre spans"
    else:
        ranges = [(10202, 10364), (11546, 11714), (11840, 11966)]
        labels = ["Baseline", "Temporal trial"]
        legend = "NW inbound    /    white: visual picks    green: queue spans"
        rows, events = run(inputs(next(clips("main"))), False, identity=True)
        z = table(rows)
        pd.testing.assert_frame_equal(z, base[z.columns])
        events = pd.DataFrame(
            events, columns=["frame", "episode", "phase", "band", "tail", "head", "ids"]
        )
        events.to_csv(
            (folder if output == dest else output) / "queue-episodes.csv",
            index=False,
            mode="x",
        )
        print(events.phase.value_counts(), flush=True)
    tables = [
        base,
        pd.read_csv(output / ("causal-line.csv" if zero else "waiting.csv")),
    ]
    marks = json.loads((root / "temporal-marks.json").read_text())
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cmd = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1536x944",
        "-r",
        "10",
        "-i",
        "-",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output / ("zero-review.mp4" if zero else "waiting.mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for start, end in ranges:
            cap.set(1, start)
            for f in range(start, end + 1, 6):
                ok, a = cap.read()
                assert ok
                for _ in range(5):
                    cap.grab()
                out = np.full((944, 1536, 3), 22, np.uint8)
                for i, q in enumerate(tables):
                    b = a.copy()
                    for p in marks.get(str(f), []):
                        cv2.circle(
                            b,
                            np.int32(np.array(p) / 0.3 + [2240, 0]),
                            28,
                            (255, 255, 255),
                            5,
                            16,
                        )
                    for g in q[q.source_frame.eq(f)].itertuples():
                        xy = np.int32(points(g))
                        cv2.polylines(b, [xy], False, (130, 245, 75), 12, 16)
                        for p in xy[[0, -1]]:
                            cv2.circle(b, p, 16, (130, 245, 75), -1)
                    x = i * 768
                    out[40:472, x : x + 768] = cv2.resize(
                        b, (768, 432), interpolation=cv2.INTER_AREA
                    )
                    out[512:, x : x + 768] = cv2.resize(
                        b[:1080, 1920:], (768, 432), interpolation=cv2.INTER_AREA
                    )
                    cv2.putText(
                        out,
                        labels[i] + f"   /   {f}",
                        (x + 12, 27),
                        0,
                        0.7,
                        (245, 245, 245),
                        1,
                        16,
                    )
                    cv2.putText(
                        out, legend, (x + 12, 498), 0, 0.56, (245, 245, 245), 1, 16
                    )
                for _ in range(13 if str(f) in marks else 1):
                    proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

    cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["waiting", "zero"])
    parser.add_argument("action", choices=["evaluate", "video"])
    parser.add_argument("--output", type=Path, default=dest)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (evaluate if args.action == "evaluate" else video)(args.mode == "zero", args.output)
