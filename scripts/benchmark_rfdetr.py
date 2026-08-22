from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from rfdetr import RFDETRNano, RFDETRSmall
from rfdetr.assets.coco_classes import COCO_CLASSES
from torchvision.ops import batched_nms

from video_intelligence.l1 import (
    CLASS_COLORS,
    ROAD_USER_NAMES,
    DetectionSet,
    filter_to_roi,
    load_roi_polygons,
    ownership_bounds,
    tile_starts,
)


VARIANTS = {"nano": RFDETRNano, "small": RFDETRSmall}


def predict_tiles(
    model: RFDETRNano | RFDETRSmall,
    frame: np.ndarray,
    tile_size: int,
    overlap: float,
    image_size: int,
    confidence: float,
) -> DetectionSet:
    height, width = frame.shape[:2]
    x_starts = tile_starts(width, tile_size, overlap)
    y_starts = tile_starts(height, tile_size, overlap)
    boxes_batches: list[np.ndarray] = []
    score_batches: list[np.ndarray] = []
    class_batches: list[np.ndarray] = []
    allowed_classes = {
        class_id for class_id, name in COCO_CLASSES.items() if name in ROAD_USER_NAMES
    }

    for y_index, y in enumerate(y_starts):
        core_top, core_bottom = ownership_bounds(y_starts, y_index, tile_size, height)
        for x_index, x in enumerate(x_starts):
            core_left, core_right = ownership_bounds(x_starts, x_index, tile_size, width)
            tile = frame[y : min(y + tile_size, height), x : min(x + tile_size, width)]
            image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            detections = model.predict(
                image,
                threshold=confidence,
                shape=(image_size, image_size),
                include_source_image=False,
            )
            classes = np.asarray(detections.class_id, dtype=np.int32)
            keep_class = np.isin(classes, list(allowed_classes))
            if not keep_class.any():
                continue
            boxes = np.asarray(detections.xyxy, dtype=np.float32)[keep_class]
            scores = np.asarray(detections.confidence, dtype=np.float32)[keep_class]
            classes = classes[keep_class]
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
                boxes_batches.append(boxes[owned])
                score_batches.append(scores[owned])
                class_batches.append(classes[owned])

    if not boxes_batches:
        return DetectionSet.empty()
    boxes = np.concatenate(boxes_batches)
    scores = np.concatenate(score_batches)
    classes = np.concatenate(class_batches)
    keep = batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(classes.astype(np.int64)),
        0.50,
    ).cpu().numpy()
    return DetectionSet(boxes[keep], scores[keep], classes[keep])


def draw(frame: np.ndarray, detections: DetectionSet, width: int) -> np.ndarray:
    scale = min(1.0, width / frame.shape[1])
    output = cv2.resize(
        frame,
        (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    for box, score, class_id in zip(detections.boxes, detections.scores, detections.classes):
        name = COCO_CLASSES[int(class_id)]
        color = CLASS_COLORS[name]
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
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="small")
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--confidence", type=float, default=0.08)
    parser.add_argument("--roi-config", default="configs/l1_rois.json")
    parser.add_argument("--video-name", default="Intersection_Merged.MP4")
    parser.add_argument("--output-dir", default="artifacts/l1/detector_benchmark/rfdetr")
    args = parser.parse_args()

    image_path = Path(args.image)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(image_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = VARIANTS[args.variant]()
    model.optimize_for_inference(compile=False)
    load_seconds = time.perf_counter() - started
    inference_started = time.perf_counter()
    detections = predict_tiles(
        model,
        frame,
        args.tile_size,
        args.overlap,
        args.image_size,
        args.confidence,
    )
    inference_seconds = time.perf_counter() - inference_started
    rois = load_roi_polygons(
        args.roi_config, args.video_name, frame.shape[1], frame.shape[0]
    )
    detections = filter_to_roi(detections, rois)

    preview_path = output_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), draw(frame, detections, 1920))
    counts = Counter(COCO_CLASSES[int(class_id)] for class_id in detections.classes)
    summary = {
        "variant": args.variant,
        "image_size": args.image_size,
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
