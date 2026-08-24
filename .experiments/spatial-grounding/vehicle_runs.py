"""Vehicle runs: run one study per process; see README for inputs."""


def run_bus_eval():
    from pathlib import Path
    import sys, json
    import pandas as pd, numpy as np

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parents[1]))
    from bus_layer import families

    out = root / "bus-flow"
    a = pd.read_csv(root / "rider-flow/tracks.csv")
    b = pd.read_csv(out / "tracks.csv")
    ids = [80, 82, 278]
    x = a[a.track_id.isin(ids)]
    y = b[b.track_id.isin(ids)]
    assert y.track_id.nunique() == 1 and y.source_frame.is_unique
    assert set(x.source_frame) == set(y.source_frame)
    assert y.lane.eq("outer").all()
    keys = ["source_frame", "track_id"]

    def control(d):
        return (
            d[~d.track_id.isin(ids)]
            .set_index(keys)
            .sort_index()
            .drop(columns="queue_candidate")
        )

    pd.testing.assert_frame_equal(control(a), control(b))
    assert (out / "routes.csv").read_bytes() == (
        root / "rider-flow/routes.csv"
    ).read_bytes()
    for label, g in [("before", x), ("after", y)]:
        print(
            label,
            len(g),
            g.lane.count(),
            g.queue_candidate.sum(),
            g[g.queue_candidate].source_frame.duplicated().sum(),
        )
    print(
        "other queue flag changes",
        sum(
            a.set_index(keys).loc[control(a).index, "queue_candidate"]
            != b.set_index(keys).loc[control(b).index, "queue_candidate"]
        ),
    )

    # Control cases: close parallel buses, brief overlap, different trajectories,
    # stationarity, plus a pair of overlapping fragments moving together.
    def track(i, offset, speed=8, n=20):
        x = offset + np.arange(n) * speed
        return pd.DataFrame(
            dict(
                source_frame=np.arange(n) * 6,
                track_id=i,
                class_name="bus",
                x=x,
                y=10,
                x1=x - 110,
                x2=x + 110,
                y1=0,
                y2=130,
            )
        )

    for other in [track(2, 140), track(2, 10, n=5), track(2, 100, -8), track(2, 20, 0)]:
        assert not families(pd.concat([track(1, 0), other]))
    assert families(pd.concat([track(1, 0), track(2, 40)])) == [[1, 2]]
    # Inspect independent saved tracker replays for unintended matches.
    for clip in ["Intersection120", "Multi_Road120", "Intersection330"]:
        rows = json.loads(
            (root.parent / "tracking/merge" / (clip + ".json")).read_text()
        )["base"]
        d = pd.DataFrame(
            rows,
            columns=["source_frame", "track_id", "class_name", "x1", "y1", "x2", "y2"],
        )
        d["class_name"] = np.where(d.class_name == 4, "bus", "other")
        d["x"] = (d.x1 + d.x2) * 0.375 / 2
        d["y"] = (d.y1 + d.y2) * 0.375 / 2
        print(
            clip,
            "bus IDs",
            d[d.class_name == "bus"].track_id.nunique(),
            "families",
            families(d),
        )


def run_bus_video():
    from pathlib import Path
    import cv2, numpy as np, pandas as pd, subprocess

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    out = root / "bus-flow"
    d = pd.read_csv(repo / "artifacts/l3/approach30/kinematics.csv")
    a = d[d.kinematics_valid & d.track_id.isin([80, 82, 278])]
    b = pd.read_csv(out / "merged.csv")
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
            "1440x640",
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
            str(out / "bus.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for start in [9890, 10640]:
            cap.set(1, start)
            for i in range(25):
                if i:
                    for _ in range(5):
                        assert cap.grab()
                ok, im = cap.read()
                assert ok
                f = start + i * 6
                view = np.full((640, 1440, 3), (23, 19, 16), np.uint8)
                x, y = (3120, 98) if start == 9890 else (2430, 515)
                for j, data in enumerate([a, b]):
                    v = view[64:584, j * 720 : j * 720 + 720]
                    v[:] = im[y : y + 520, x : x + 720]
                    sub = data[data.source_frame == f]
                    c = (203, 246, 65) if j else (50, 195, 255)
                    for n, p in enumerate(sub.itertuples()):
                        cv2.rectangle(
                            v,
                            (round(p.x1) - x, round(p.y1) - y),
                            (round(p.x2) - x, round(p.y2) - y),
                            c if not n else (255, 139, 237),
                            3,
                            16,
                        )
                    ids = " + ".join("#" + str(i) for i in sub.track_id) or "No track"
                    cv2.putText(
                        view,
                        ["Original", "Consolidated"][j] + "    /    " + ids,
                        (720 * j + 20, 42),
                        0,
                        0.84,
                        c,
                        2,
                        16,
                    )
                view[64:584, 718:722] = 23
                cv2.putText(
                    view,
                    f"Baner Road     /     {f * 1001 / 30000:.1f} s     /     Frame {f}",
                    (20, 620),
                    0,
                    0.74,
                    (240, 240, 240),
                    2,
                    16,
                )
                ff.stdin.write(view.tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait() == 0


def run_south_probe():
    from pathlib import Path
    import sys, cv2, numpy as np, pandas as pd

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    sys.path[:0] = [
        str(repo),
        str(repo / ".experiments/ednet-tensorrt-cpp/python-packages"),
    ]
    from video_intelligence import l1

    net = l1.RoadUserDetector(
        "ednet-trt",
        str(
            repo
            / ".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine"
        ),
        "0",
        1280,
        0.15,
        0.5,
        800,
        False,
    )
    polys = l1.load_roi_polygons(
        str(repo / "configs/l1_rois.json"), "Intersection_Merged.MP4", 3840, 2160
    )
    cap = cv2.VideoCapture(str(repo / "artifacts/originals/Intersection_Merged.MP4"))
    cap.set(1, 10580)
    rows = []
    for i in range(25):
        if i:
            for _ in range(5):
                assert cap.grab()
        ok, im = cap.read()
        assert ok
        x, y = (
            np.interp(i, [0, 12, 24], [766, 846, 934]) * 3,
            np.interp(i, [0, 12, 24], [481, 540, 617]) * 3,
        )
        d = net._infer(im[880:, 2048:3328])
        boxes = d.boxes + np.float32([2048, 880, 2048, 880])
        for box, c, q in zip(boxes, d.classes, d.scores):
            a, b, u, v = map(float, box)
            cx, cy = (a + u) / 2, (b + v) / 2
            if np.hypot(cx - x, cy - y) > 75:
                continue
            gap = max(cv2.pointPolygonTest(p, (cx, v), True) for p in polys)
            rows.append([10580 + 6 * i, net.names[int(c)], q, a, b, u, v, gap])
    cap.release()
    p = pd.DataFrame(
        rows,
        columns=["frame", "class", "confidence", "x1", "y1", "x2", "y2", "signed_px"],
    )
    p.to_csv(root / "bus-flow/south.csv", index=False)
    print(p.frame.nunique(), p["class"].value_counts(), p.signed_px.describe())


def run_south_replay():
    from pathlib import Path
    import sys, numpy as np, pandas as pd

    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    sys.path.insert(0, str(repo))
    from video_intelligence import l1

    out = root / "bus-flow"
    p = pd.read_csv(out / "south.csv")
    polys = l1.load_roi_polygons(
        str(repo / "configs/l1_rois.json"), "Intersection_Merged.MP4", 3840, 2160
    )
    # Test only the lower edge of this road. Not a global buffer on every ROI.
    extension = np.int32([[2050, 1350], [2430, 1350], [3360, 2160], [2850, 2160]])
    frame = np.zeros((2160, 3840, 3), np.uint8)
    rows = []
    for name, roi in [("base", polys), ("trial", polys + [extension])]:
        tracker = l1.make_tracker("fasttrack", 0.35, 0.15, 30, "0")
        for f, g in p.groupby("frame"):
            d = l1.DetectionSet(
                g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                g.confidence.to_numpy(np.float32),
                g["class"].map({"bus": 4, "van": 6}).to_numpy(np.int32),
            )
            d = l1.filter_to_roi(d, roi)
            tracks = l1.update_tracker(tracker, d, frame, l1.EDNET_CANONICAL_NAMES)
            rows.append(
                [
                    name,
                    f,
                    len(d),
                    len(tracks),
                    " ".join(str(t.track_id) for t in tracks),
                ]
            )
    r = pd.DataFrame(rows, columns=["mode", "frame", "boxes", "tracks", "ids"])
    print(r.groupby(["mode", "ids"]).size())
    r.to_csv(out / "south-trial.csv", index=False)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "bus_eval": run_bus_eval,
        "bus_video": run_bus_video,
        "south_probe": run_south_probe,
        "south_replay": run_south_replay,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
