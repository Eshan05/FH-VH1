"""Network runs: run one study per process; see README for inputs."""


def run_network_queue_review():
    """Show representative small members and the boundary case against registered video."""
    from collections import defaultdict

    import cv2
    import numpy as np
    import pandas as pd

    from approach_views import S, images, save, transform
    from continuity_base import clips
    from network_evidence import DEST, primary
    from network_queues import geometry
    from road_metrics import along

    def cards():
        path = DEST / str(primary) / "map"
        k = pd.read_csv(path / "samples.csv.gz")
        q = pd.read_csv(path / "queues.csv")
        body = pd.read_csv(path / "body-comparison.csv")
        pairs = defaultdict(list)
        for _, g in q[q.small_members.gt(0)].groupby("ids"):
            a = g[g.visible_m.notna()]
            if not len(a):
                a = g
            r = a.iloc[len(a) // 2]
            pairs[r.source_frame].append((r, "mixed"))
        for r in [q.loc[q.span_m.idxmax()], body.loc[body.visible_m.idxmax()]]:
            pairs[r.source_frame].append(
                (r, "large control" if "test" not in r else "mixed")
            )
        c = next(clips("main"))
        result = []
        for f, raw in images(sorted(pairs)):
            for p, title in pairs[f]:
                band = geometry()[p.band]
                ids = [int(t) for t in p.ids.split()]
                z = k[(k.source_frame == f) & k.track_id.isin(ids)]
                x = (z.x.min() + z.x.max()) / 2
                y = z.y.mean()
                panel = np.full((170, 1024, 3), (26, 24, 21), np.uint8)
                hole = np.eye(3)
                hole[:2, 2] = [512 - x, 70 - y]
                panel[30:] = cv2.warpPerspective(raw, hole @ c.matrix(f), (1024, 140))
                desc = f"{f}   {title}   {p.band}    {p.ids}     {p.body_status}"
                cv2.putText(
                    panel,
                    desc,
                    (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 255, 255),
                    1,
                    16,
                )
                for r in z.itertuples():
                    pt = round(r.x - x + 512), round(r.y - y + 100)
                    color = (140, 252, 123) if r.body else (68, 219, 255)
                    cv2.circle(panel, pt, 13, color, 2, 16)
                if np.isfinite(p.visible_m):
                    tips = along(band.axis, [p.body_tail_m, p.body_head_m])
                    for x1, y1 in np.rint(transform(hole @ S, tips)).astype(int):
                        cv2.line(
                            panel, (x1, y1 + 10), (x1, y1 + 50), (250, 222, 88), 2, 16
                        )
                result.append(panel)
        for i in range(0, len(result), 5):
            dest = DEST / "review" / f"groups-{i // 5 + 1}.jpg"
            if dest.exists():
                raise FileExistsError(dest)
            save(dest, np.vstack(result[i : i + 5]))

    cards()


def run_network_review():
    """Contact sheets of the sampled camera images, never drawn from the map backdrop."""
    import argparse
    from collections import defaultdict

    import cv2
    import numpy as np
    import pandas as pd

    from approach_views import images, save
    from continuity_base import clips, stride
    from network_evidence import DEST, read
    from network_base import A

    review = DEST / "review"

    def selected(q):
        z = q.iloc[np.rint(np.linspace(0, len(q) - 1, 5)).astype(int)]
        return list(z.itertuples())

    def requests(clip):
        path = DEST / str(clip)
        k, info = read(path)
        for r in info[~info.original_crossing].itertuples():
            p = k[k.piece.eq(r.piece)]
            scene = p[p.source_frame.between(r.first - 3 * stride, r.last + 3 * stride)]
            yield (
                f"{clip} / {r.track_id}   {r.origin} > {r.destination}",
                selected(scene),
            )
        ex = pd.read_csv(path / "extensions.csv")
        for (tid, sign, f), g in ex.groupby(["track_id", "step", "anchor_frame"]):
            q = k[k.track_id.eq(tid)]
            t = q[
                q.source_frame.between(
                    min(f, g.source_frame.min()), max(f, g.source_frame.max())
                )
            ]
            yield (
                f"{clip} / {tid}   {'A' if g.arm.iloc[0] == A else 'B'}   {'out' if sign > 0 else 'in'}   +{len(g)}",
                selected(t),
            )

    def one_ended(clip):
        path = DEST / str(clip)
        k, _ = read(path)
        q = pd.read_csv(path / "map" / "partial.csv")
        for r in q.nlargest(7, "samples").itertuples():
            t = k[
                k.piece.eq(r.piece)
                & k.source_frame.between(min(r.first, r.gate), max(r.last, r.gate))
            ]
            yield (
                f"{clip} / {r.track_id}   {r.leg} {r.flow}   {r.samples} observations",
                selected(t),
            )

    def sheets(partial=False):
        review.mkdir(exist_ok=True)
        cv2.setNumThreads(2)
        rows = []
        for c in clips("main" if partial else "all"):
            todo = defaultdict(list)
            for title, sequence in (one_ended if partial else requests)(c.name):
                row = np.full((154, 5 * 146, 3), (26, 24, 21), np.uint8)
                rows.append(row)
                cv2.putText(
                    row,
                    title,
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                for j, p in enumerate(sequence):
                    todo[p.source_frame].append((row, j, p))
            for f, raw in images(sorted(todo)):
                for row, j, p in todo.pop(f):
                    off = np.eye(3)
                    off[:2, 2] = [72 - p.x, 62 - p.y]
                    im = cv2.warpPerspective(raw, off @ c.matrix(f), (144, 124))
                    col = (0, 220, 255) if p.stage == "arm crop" else (92, 237, 141)
                    cv2.circle(im, (72, 62), 11, col, 1, cv2.LINE_AA)
                    cv2.putText(
                        im,
                        str(f),
                        (5, 118),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (16, 16, 16),
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        im,
                        str(f),
                        (5, 118),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        col,
                        1,
                        cv2.LINE_AA,
                    )
                    row[26:150, j * 146 : j * 146 + 144] = im
            if todo:
                raise ValueError("Missing review frames")
        for i in range(0, len(rows), 7):
            label = "partial" if partial else "tails"
            p = review / f"{label}-{i // 7 + 1}.jpg"
            if p.exists():
                raise FileExistsError(p)
            save(p, np.vstack(rows[i : i + 7]))
            print(p.name, len(rows[i : i + 7]))

    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    sheets(p.parse_args().partial)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "network_queue_review": run_network_queue_review,
        "network_review": run_network_review,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
