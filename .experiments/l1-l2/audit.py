"""Standalone diagnostics for existing L1/L2 files; never modify the input data."""

import argparse
from pathlib import Path

import pandas as pd

ROAD = ["car", "van", "truck", "bus"]
VEHICLES = ROAD + ["motorcycle", "tricycle"]
ACC = "p95_abs_acceleration_mps2"
IDENTITY = [
    "video",
    "source_frame",
    "processed_frame",
    "time_seconds",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "bottom_x",
    "bottom_y",
    "telemetry_time_seconds",
    "focal_mm",
    "digital_zoom",
    "kinematics_valid",
]


def sizes(path):
    data = pd.read_csv(path)
    d = data[data.class_name.isin(VEHICLES)].copy()
    d["w"] = d.x2 - d.x1
    d["h"] = d.y2 - d.y1
    d["area"] = d.w * d.h
    print(d.groupby("class_name")[["w", "h", "area"]].quantile([0.5, 0.9]))
    print(
        d.loc[d.groupby("track_id").area.idxmax()]
        .nlargest(15, "area")
        .to_string(index=False)
    )


def summary(folder):
    data = pd.read_csv(folder / "kinematic_track_summaries.csv", index_col="track_id")
    if not data.index.is_unique:
        raise ValueError(f"Duplicate track IDs in {folder}")
    return data


def sweep(folder):
    d = summary(folder)
    print(
        d.groupby("class_name")[
            ["median_speed_kmh", "p95_speed_kmh", "median_abs_acceleration_mps2"]
        ].median()
    )
    print(
        d[(d.observations >= 20) & d.median_speed_kmh.between(3, 80)]
        .nlargest(25, "observations")
        .to_string()
    )
    long = d[d.observations >= 100]
    print(
        "tracks, long, long median zero, long p95 <= 1.5",
        len(d),
        len(long),
        (long.median_speed_kmh == 0).sum(),
        (long.p95_speed_kmh <= 1.5).sum(),
    )
    print("min_obs,above_kmh,group,count,median_kmh,median_p95_abs_acceleration")
    for n in (1, 15, 25, 50):
        for threshold in (0, 1.5, 3, 5, 8, 10):
            moving = d[(d.observations >= n) & (d.median_speed_kmh > threshold)]
            for group, classes in {
                "road": ROAD,
                "vehicle": VEHICLES,
                "person": ["person"],
                "all": d.class_name.unique(),
            }.items():
                sample = moving[moving.class_name.isin(classes)]
                if not sample.empty:
                    print(
                        n,
                        threshold,
                        group,
                        len(sample),
                        sample.median_speed_kmh.median(),
                        sample[ACC].median(),
                        sep=",",
                    )
    rows = pd.read_csv(folder / "kinematics.csv")
    valid = rows[rows.kinematics_valid]
    moving = valid[valid.speed_kmh > 1.5]
    people = moving[moving.class_name == "person"]
    vehicles = moving[moving.class_name.isin(VEHICLES)]
    print(
        "valid rows, walking and vehicle median km/h",
        len(valid),
        people.speed_kmh.median(),
        vehicles.speed_kmh.median(),
    )
    print(
        "moving absolute acceleration",
        pd.concat([people, vehicles]).acceleration_mps2.abs().quantile([0.5, 0.95]),
    )
    print(
        "valid absolute acceleration p95", valid.acceleration_mps2.abs().quantile(0.95)
    )


def compare(before, after):
    def keys(folder):
        return (
            pd.read_csv(folder / "kinematics.csv", usecols=IDENTITY)
            .sort_values(["source_frame", "track_id"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        keys(before), keys(after), check_exact=True, check_like=True
    )
    a, b = summary(before).sort_index(), summary(after).sort_index()
    pd.testing.assert_frame_equal(
        a[["class_name", "observations"]],
        b[["class_name", "observations"]],
        check_exact=True,
    )
    changes = b[[ACC, "median_speed_kmh"]] - a[[ACC, "median_speed_kmh"]]
    for threshold in (0, 1.5):
        delta = changes[a.median_speed_kmh > threshold]
        speed = delta.median_speed_kmh
        print(
            "baseline km/h above, n, median change, median absolute change",
            threshold,
            len(delta),
            speed.median(),
            speed.abs().median(),
        )
        print(
            "acceleration p95 improved, worse, median delta",
            (delta[ACC] < 0).sum(),
            (delta[ACC] > 0).sum(),
            delta[ACC].median(),
        )


def sift(satellite, video, output):
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 3596)
        ok, drone = capture.read()
    finally:
        capture.release()
    image = cv2.imread(str(satellite))
    if image is None or not ok:
        raise ValueError("Cannot decode map or frame 3596")
    output.mkdir(parents=True, exist_ok=True)
    grid = cv2.resize(drone, (1920, 1080))
    for axis, extent in enumerate((1920, 1080)):
        for pos in range(0, extent, 100):
            start, end = (
                ((pos, 0), (pos, 1080)) if axis == 0 else ((0, pos), (1920, pos))
            )
            cv2.line(grid, start, end, (0, 255, 255))
            cv2.putText(
                grid,
                str(pos * 2),
                (start[0] + 3, start[1] + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
            )
    if not cv2.imwrite(str(output / "grid.jpg"), grid):
        raise OSError("Failed to write grid")
    detector = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.02)
    (a, da), (b, db) = [
        detector.detectAndCompute(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None)
        for x in (image, drone)
    ]
    if da is None or db is None or len(db) < 2:
        raise ValueError("Insufficient features")
    good = [
        m
        for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
        if m.distance < 0.68 * n.distance
    ]
    print("map, drone, ratio matches", len(a), len(b), len(good))
    if len(good) >= 4:
        src = np.float32([a[m.queryIdx].pt for m in good])
        dst = np.float32([b[m.trainIdx].pt for m in good])
        matrix, mask = cv2.findHomography(
            src, dst, cv2.USAC_MAGSAC, 5.0, maxIters=10000, confidence=0.999
        )
        print("inliers", int(mask.sum()) if matrix is not None else 0)
    if not cv2.imwrite(
        str(output / "matches.jpg"),
        cv2.drawMatches(image, a, drone, b, good, None, flags=2),
    ):
        raise OSError("Failed to write matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for fn, fields in (
        (sizes, ["tracks"]),
        (sweep, ["folder"]),
        (compare, ["baseline", "stabilized"]),
        (sift, ["map", "video", "output"]),
    ):
        sub = subs.add_parser(fn.__name__)
        for field in fields:
            sub.add_argument(field, type=Path)
        sub.set_defaults(fn=fn, fields=fields)
    args = parser.parse_args()
    args.fn(*(getattr(args, name) for name in args.fields))
