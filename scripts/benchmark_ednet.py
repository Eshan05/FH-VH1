from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

from video_intelligence.l1 import (
    CLASS_COLORS,
    DetectionSet,
    filter_to_roi,
    load_roi_polygons,
    ownership_bounds,
    tile_starts,
)


EDNET_ROOT = Path(".experiments/EDNet").resolve()
if not EDNET_ROOT.is_dir():
    raise FileNotFoundError(
        "EDNet checkout not found at .experiments/EDNet. "
        "Clone https://github.com/zsniko/EDNet there first."
    )
sys.path.insert(0, str(EDNET_ROOT))

from ednet import EDNet  # noqa: E402


COLORS = {
    **CLASS_COLORS,
    "people": (60, 160, 255),
    "pedestrian": (66, 180, 255),
    "van": (255, 210, 70),
    "tricycle": (210, 110, 255),
    "awning-tricycle": (180, 80, 255),
    "motor": (255, 90, 230),
}


def infer(model: EDNet, image: np.ndarray, args: argparse.Namespace) -> DetectionSet:
    result = model.predict(
        source=image,
        imgsz=args.image_size,
        conf=args.confidence,
        iou=0.70,
        max_det=args.max_detections,
        device=args.device,
        half=False,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return DetectionSet.empty()
    return DetectionSet(
        result.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
        result.boxes.conf.detach().cpu().numpy().astype(np.float32),
        result.boxes.cls.detach().cpu().numpy().astype(np.int32),
    )


def predict_tiles(
    model: EDNet, frame: np.ndarray, args: argparse.Namespace
) -> DetectionSet:
    height, width = frame.shape[:2]
    x_starts = tile_starts(width, args.tile_size, args.overlap)
    y_starts = tile_starts(height, args.tile_size, args.overlap)
    batches: list[DetectionSet] = []

    for y_index, y in enumerate(y_starts):
        core_top, core_bottom = ownership_bounds(
            y_starts, y_index, args.tile_size, height
        )
        for x_index, x in enumerate(x_starts):
            core_left, core_right = ownership_bounds(
                x_starts, x_index, args.tile_size, width
            )
            tile = frame[
                y : min(y + args.tile_size, height),
                x : min(x + args.tile_size, width),
            ]
            detections = infer(model, tile, args)
            if not len(detections):
                continue
            boxes = detections.boxes.copy()
            boxes[:, [0, 2]] += x
            boxes[:, [1, 3]] += y
            centers_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
            centers_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
            owned = (
                (centers_x >= core_left)
                & (centers_x < core_right)
                & (centers_y >= core_top)
                & (centers_y < core_bottom)
            )
            if owned.any():
                batches.append(
                    DetectionSet(
                        boxes[owned],
                        detections.scores[owned],
                        detections.classes[owned],
                    )
                )

    if not batches:
        return DetectionSet.empty()
    boxes = np.concatenate([batch.boxes for batch in batches])
    scores = np.concatenate([batch.scores for batch in batches])
    classes = np.concatenate([batch.classes for batch in batches])
    keep = batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(classes.astype(np.int64)),
        args.nms_iou,
    ).cpu().numpy()
    return DetectionSet(boxes[keep], scores[keep], classes[keep])


def draw(
    frame: np.ndarray,
    detections: DetectionSet,
    names: dict[int, str],
    width: int,
) -> np.ndarray:
    scale = min(1.0, width / frame.shape[1])
    output = cv2.resize(
        frame,
        (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    for box, score, class_id in zip(
        detections.boxes, detections.scores, detections.classes
    ):
        name = names[int(class_id)]
        color = COLORS.get(name, (220, 220, 220))
        x1, y1, x2, y2 = np.rint(box * scale).astype(int)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            output,
            f"{name} {score:.2f}",
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default=".experiments/EDNet/pretrained/medium.pt")
    parser.add_argument("--mode", choices=("full", "tiled"), default="tiled")
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--max-detections", type=int, default=1000)
    parser.add_argument("--device", default="0")
    parser.add_argument("--roi-config", default="configs/l1_rois.json")
    parser.add_argument("--video-name", default="Intersection_Merged.MP4")
    parser.add_argument("--output-dir", default="artifacts/l1/detector_benchmark/ednet")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(args.image)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = EDNet(args.weights)
    load_seconds = time.perf_counter() - started
    inference_started = time.perf_counter()
    detections = (
        predict_tiles(model, frame, args)
        if args.mode == "tiled"
        else infer(model, frame, args)
    )
    inference_seconds = time.perf_counter() - inference_started
    rois = load_roi_polygons(
        args.roi_config, args.video_name, frame.shape[1], frame.shape[0]
    )
    detections = filter_to_roi(detections, rois)

    preview_path = output_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), draw(frame, detections, model.names, 1920))
    counts = Counter(model.names[int(class_id)] for class_id in detections.classes)
    summary = {
        "weights": str(Path(args.weights).resolve()),
        "mode": args.mode,
        "image_size": args.image_size,
        "confidence": args.confidence,
        "detections": len(detections),
        "counts": dict(sorted(counts.items())),
        "load_seconds": round(load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "preview": str(preview_path.resolve()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
