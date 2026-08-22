from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


ROAD_USER_NAMES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
EDNET_ROAD_USER_NAMES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
EDNET_CLASS_REMAP = {
    0: 0,  # pedestrian -> person
    1: 0,  # people -> person
    2: 1,  # bicycle
    3: 2,  # car
    4: 6,  # van
    5: 5,  # truck
    6: 7,  # tricycle
    7: 7,  # awning-tricycle -> tricycle
    8: 4,  # bus
    9: 3,  # motor -> motorcycle
}
EDNET_CANONICAL_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
    6: "van",
    7: "tricycle",
}
GEOTRAX_CLASS_REMAP = {
    0: 2,  # Car (including vans) -> car
    1: 4,  # Bus -> bus
    2: 5,  # Truck -> truck
    3: 3,  # Motorcycle -> motorcycle
}
GEOTRAX_CANONICAL_NAMES = {
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}
CLASS_COLORS = {
    "person": (66, 180, 255),
    "bicycle": (255, 190, 80),
    "car": (80, 220, 90),
    "motorcycle": (255, 90, 230),
    "bus": (40, 170, 255),
    "truck": (255, 120, 50),
    "pedestrian": (66, 180, 255),
    "people": (60, 160, 255),
    "van": (255, 210, 70),
    "tricycle": (210, 110, 255),
    "awning-tricycle": (180, 80, 255),
    "motor": (255, 90, 230),
}


@dataclass(frozen=True)
class DetectionSet:
    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray

    @classmethod
    def empty(cls) -> "DetectionSet":
        return cls(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            classes=np.empty((0,), dtype=np.int32),
        )

    def __len__(self) -> int:
        return len(self.scores)


@dataclass(frozen=True)
class Track:
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int
    confidence: float
    class_id: int


@dataclass(frozen=True)
class RunConfig:
    video: str
    backend: str
    model: str
    start_seconds: float
    duration_seconds: float
    stride: int
    mode: str
    tile_size: int
    overlap: float
    tile_merge: str
    image_size: int
    confidence: float
    nms_iou: float
    track_high_confidence: float
    track_buffer: int
    device: str
    fp16: bool
    roi_config: str | None
    tracker: str


def tile_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    """Cover an axis completely while keeping the final tile flush with its edge."""
    if length <= tile_size:
        return [0]
    step = max(1, round(tile_size * (1.0 - overlap)))
    final_start = length - tile_size
    starts = list(range(0, final_start + 1, step))
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def ownership_bounds(starts: list[int], index: int, tile_size: int, axis_length: int) -> tuple[float, float]:
    """Split tile overlaps so each detection center is owned by exactly one tile."""
    start = starts[index]
    left = 0.0 if index == 0 else (start + starts[index - 1] + tile_size) / 2.0
    right = (
        float(axis_length)
        if index == len(starts) - 1
        else (start + tile_size + starts[index + 1]) / 2.0
    )
    return left, right


def load_roi_polygons(
    config_path: str | None, video_name: str, width: int, height: int
) -> list[np.ndarray]:
    if not config_path:
        return []
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"ROI configuration not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    normalized_polygons = data.get(video_name, [])
    polygons: list[np.ndarray] = []
    for polygon in normalized_polygons:
        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f"Invalid ROI polygon for {video_name} in {path}")
        points[:, 0] *= width
        points[:, 1] *= height
        polygons.append(points.astype(np.int32))
    return polygons


def filter_to_roi(detections: DetectionSet, polygons: list[np.ndarray]) -> DetectionSet:
    if not polygons or not len(detections):
        return detections
    ground_points = np.column_stack(
        (
            (detections.boxes[:, 0] + detections.boxes[:, 2]) / 2.0,
            detections.boxes[:, 3],
        )
    )
    inside = np.asarray(
        [
            any(cv2.pointPolygonTest(polygon, tuple(point), False) >= 0 for polygon in polygons)
            for point in ground_points
        ],
        dtype=bool,
    )
    return DetectionSet(detections.boxes[inside], detections.scores[inside], detections.classes[inside])


class RoadUserDetector:
    def __init__(
        self,
        backend: str,
        model_path: str,
        device: str,
        image_size: int,
        confidence: float,
        nms_iou: float,
        max_detections: int,
        use_fp16: bool,
    ) -> None:
        self.backend = backend
        self._roi_mask_key: tuple[object, ...] | None = None
        self._roi_mask: np.ndarray | None = None
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.max_detections = max_detections
        if backend == "ednet-trt":
            from .ednet_trt import EDNetEngine

            self.engine = EDNetEngine(Path(model_path), device, image_size)
            self.names = EDNET_CANONICAL_NAMES
            return
        if backend == "ednet":
            ednet_root = Path(".experiments/EDNet").resolve()
            if not ednet_root.is_dir():
                raise FileNotFoundError(
                    "EDNet checkout not found at .experiments/EDNet. "
                    "Clone https://github.com/zsniko/EDNet there first."
                )
            sys.path.insert(0, str(ednet_root))
            from ednet import EDNet

            self.model = EDNet(model_path)
        else:
            self.model = YOLO(model_path)
        self.device = device
        self.image_size = image_size
        self.use_fp16 = use_fp16 and device != "cpu"
        self.source_names = self.model.names
        if backend == "ednet":
            self.names = EDNET_CANONICAL_NAMES
            allowed_names = EDNET_ROAD_USER_NAMES
            self.allowed_classes = [
                class_id for class_id, name in self.source_names.items() if name in allowed_names
            ]
        elif backend == "geotrax":
            self.names = GEOTRAX_CANONICAL_NAMES
            self.allowed_classes = list(GEOTRAX_CLASS_REMAP)
        else:
            self.names = self.source_names
            self.allowed_classes = [
                class_id
                for class_id, name in self.source_names.items()
                if name in ROAD_USER_NAMES
            ]
        if not self.allowed_classes:
            raise ValueError(f"Model {model_path!r} does not contain any supported road-user classes")

    def _get_roi_mask(
        self, width: int, height: int, polygons: list[np.ndarray]
    ) -> np.ndarray | None:
        if not polygons:
            return None
        key = (width, height, *(polygon.tobytes() for polygon in polygons))
        if key != self._roi_mask_key:
            self._roi_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(self._roi_mask, polygons, 1)
            self._roi_mask_key = key
        return self._roi_mask

    def _infer(self, image: np.ndarray) -> DetectionSet:
        if self.backend == "ednet-trt":
            rows = self.engine(image)
            # EDNet's end-to-end head already suppresses duplicates within each tile.
            rows = rows[rows[:, 4] > self.confidence]
            classes = np.asarray([EDNET_CLASS_REMAP[int(c)] for c in rows[:, 5]], dtype=np.int32)
            return DetectionSet(rows[:, :4].clip(0, image.shape[0]), rows[:, 4], classes)
        precision_args = (
            {"half": self.use_fp16}
            if self.backend == "ednet"
            else ({"quantize": 16} if self.use_fp16 else {})
        )
        result = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=0.70,
            classes=self.allowed_classes,
            max_det=self.max_detections,
            device=self.device,
            **precision_args,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return DetectionSet.empty()
        classes = result.boxes.cls.detach().cpu().numpy().astype(np.int32)
        if self.backend == "ednet":
            classes = np.asarray([EDNET_CLASS_REMAP[int(value)] for value in classes], dtype=np.int32)
        elif self.backend == "geotrax":
            classes = np.asarray(
                [GEOTRAX_CLASS_REMAP[int(value)] for value in classes], dtype=np.int32
            )
        return DetectionSet(
            boxes=result.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            scores=result.boxes.conf.detach().cpu().numpy().astype(np.float32),
            classes=classes,
        )

    def detect(
        self,
        frame: np.ndarray,
        mode: str,
        tile_size: int,
        overlap: float,
        tile_merge: str,
        roi_polygons: list[np.ndarray],
    ) -> DetectionSet:
        height, width = frame.shape[:2]
        batches: list[DetectionSet] = []
        roi_mask = self._get_roi_mask(width, height, roi_polygons)

        if mode in {"full", "hybrid"}:
            batches.append(self._infer(frame))

        if mode in {"tiled", "hybrid"}:
            x_starts = tile_starts(width, tile_size, overlap)
            y_starts = tile_starts(height, tile_size, overlap)
            for y_index, y in enumerate(y_starts):
                core_top, core_bottom = ownership_bounds(y_starts, y_index, tile_size, height)
                for x_index, x in enumerate(x_starts):
                    core_left, core_right = ownership_bounds(x_starts, x_index, tile_size, width)
                    if roi_mask is not None:
                        mask_slice = roi_mask[
                            max(0, int(core_top)) : min(height, int(np.ceil(core_bottom))),
                            max(0, int(core_left)) : min(width, int(np.ceil(core_right))),
                        ]
                        if not mask_slice.any():
                            continue
                    tile = frame[y : min(y + tile_size, height), x : min(x + tile_size, width)]
                    detections = self._infer(tile)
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
                    if tile_merge == "nms":
                        owned = np.ones(len(detections), dtype=bool)
                    if owned.any():
                        batches.append(
                            DetectionSet(boxes[owned], detections.scores[owned], detections.classes[owned])
                        )

        return filter_to_roi(self._merge(batches, width, height), roi_polygons)

    def _merge(self, batches: list[DetectionSet], width: int, height: int) -> DetectionSet:
        populated = [batch for batch in batches if len(batch)]
        if not populated:
            return DetectionSet.empty()

        boxes = np.concatenate([batch.boxes for batch in populated]).astype(np.float32)
        scores = np.concatenate([batch.scores for batch in populated]).astype(np.float32)
        classes = np.concatenate([batch.classes for batch in populated]).astype(np.int32)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)

        keep = batched_nms(
            torch.from_numpy(boxes),
            torch.from_numpy(scores),
            torch.from_numpy(classes.astype(np.int64)),
            self.nms_iou,
        ).cpu().numpy()
        if len(keep) > self.max_detections:
            keep = keep[: self.max_detections]
        return DetectionSet(boxes[keep], scores[keep], classes[keep])


def make_tracker(
    tracker_name: str,
    track_high_confidence: float,
    confidence: float,
    track_buffer: int,
    device: str,
) -> Any:
    config = IterableSimpleNamespace(**YAML.load(check_yaml(f"{tracker_name}.yaml")))
    config.track_high_thresh = track_high_confidence
    config.track_low_thresh = confidence
    config.new_track_thresh = track_high_confidence
    config.track_buffer = track_buffer
    config.device = device
    if hasattr(config, "with_reid"):
        config.with_reid = False
    return TRACKER_MAP[tracker_name](args=config)


def update_tracker(
    tracker: Any,
    detections: DetectionSet,
    frame: np.ndarray,
    names: dict[int, str],
) -> list[Track]:
    boxes = np.column_stack(
        (detections.boxes, detections.scores, detections.classes.astype(np.float32))
    ).astype(np.float32)
    result = Results(orig_img=frame, path="", names=names, boxes=boxes)
    tracked = tracker.update(result.boxes.cpu().numpy(), frame)
    return [
        Track(
            x1=float(row[0]),
            y1=float(row[1]),
            x2=float(row[2]),
            y2=float(row[3]),
            track_id=int(row[4]),
            confidence=float(row[5]),
            class_id=int(row[6]),
        )
        for row in tracked
    ]


def smooth_track_classes(
    tracks: list[Track], class_scores: dict[int, Counter[int]]
) -> list[Track]:
    """Use confidence-weighted history to prevent visible per-frame class flicker."""
    smoothed: list[Track] = []
    for track in tracks:
        class_scores[track.track_id][track.class_id] += track.confidence
        stable_class_id = class_scores[track.track_id].most_common(1)[0][0]
        smoothed.append(replace(track, class_id=stable_class_id))
    return smoothed


def compact_track_ids(tracks: list[Track], public_ids: dict[int, int]) -> list[Track]:
    """Expose stable consecutive IDs instead of sparse tracker-internal candidate IDs."""
    compacted: list[Track] = []
    for track in tracks:
        if track.track_id not in public_ids:
            public_ids[track.track_id] = len(public_ids) + 1
        compacted.append(replace(track, track_id=public_ids[track.track_id]))
    return compacted


def draw_output(
    frame: np.ndarray,
    tracks: list[Track],
    names: dict[int, str],
    trails: dict[int, deque[tuple[int, int]]],
    time_seconds: float,
    processed_fps: float,
    unique_tracks: int,
    preview_width: int,
    roi_polygons: list[np.ndarray],
    show_roi: bool,
) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(1.0, preview_width / source_width)
    output = cv2.resize(
        frame,
        (round(source_width * scale), round(source_height * scale)),
        interpolation=cv2.INTER_AREA,
    )

    if show_roi:
        mask_overlay = output.copy()
        for polygon in roi_polygons:
            scaled_polygon = np.rint(polygon * scale).astype(np.int32)
            cv2.fillPoly(mask_overlay, [scaled_polygon], (70, 210, 210))
        cv2.addWeighted(mask_overlay, 0.16, output, 0.84, 0, output)
        for polygon in roi_polygons:
            scaled_polygon = np.rint(polygon * scale).astype(np.int32)
            cv2.polylines(output, [scaled_polygon], True, (90, 230, 230), 2, cv2.LINE_AA)

    for track in tracks:
        class_name = names.get(track.class_id, str(track.class_id))
        color = CLASS_COLORS.get(class_name, (200, 200, 200))
        x1, y1, x2, y2 = [round(value * scale) for value in (track.x1, track.y1, track.x2, track.y2)]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        trail = trails[track.track_id]
        trail.append((round((track.x1 + track.x2) * 0.5 * scale), round(track.y2 * scale)))
        if len(trail) > 1:
            cv2.polylines(output, [np.asarray(trail, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

        label = f"{track.track_id} {class_name} {track.confidence:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        label_top = max(0, y1 - label_height - baseline - 4)
        cv2.rectangle(
            output,
            (x1, label_top),
            (min(output.shape[1] - 1, x1 + label_width + 6), y1),
            color,
            -1,
        )
        cv2.putText(
            output,
            label,
            (x1 + 3, max(label_height, y1 - baseline - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    hud_lines = (
        f"source {time_seconds:07.2f}s",
        f"active {len(tracks)}  unique {unique_tracks}",
        f"analysis {processed_fps:.2f} fps",
    )
    overlay = output.copy()
    cv2.rectangle(overlay, (12, 12), (260, 88), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.72, output, 0.28, 0, output)
    for line_index, line in enumerate(hud_lines):
        cv2.putText(
            output,
            line,
            (24, 35 + 22 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return output


def run(args: argparse.Namespace) -> dict[str, object]:
    video_path = Path(args.video).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video_path = output_dir / "tracked.mp4"
    tracks_csv_path = output_dir / "tracks.csv"
    track_summaries_path = output_dir / "track_summaries.csv"
    summary_path = output_dir / "summary.json"

    detector = RoadUserDetector(
        backend=args.backend,
        model_path=args.model,
        device=args.device,
        image_size=args.image_size,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        max_detections=args.max_detections,
        use_fp16=args.fp16,
    )
    tracker = make_tracker(
        args.tracker,
        args.track_high_confidence,
        args.confidence,
        args.track_buffer,
        args.device,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_fps <= 0:
        raise RuntimeError("The source video does not report a valid frame rate")

    start_frame = min(total_frames, max(0, round(args.start * source_fps)))
    requested_frames = (
        total_frames - start_frame
        if args.duration <= 0
        else max(1, round(args.duration * source_fps))
    )
    end_frame = min(total_frames, start_frame + requested_frames)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    roi_polygons = load_roi_polygons(
        None if args.no_roi else args.roi_config,
        video_path.name,
        source_width,
        source_height,
    )
    if args.roi_config and not args.no_roi and not roi_polygons:
        print(f"No ROI preset found for {video_path.name}; processing the full image", flush=True)

    writer: cv2.VideoWriter | None = None
    processed_frames = 0
    source_frame = start_frame
    unique_ids: set[int] = set()
    track_classes: dict[int, str] = {}
    class_observations: Counter[str] = Counter()
    class_scores: dict[int, Counter[int]] = defaultdict(Counter)
    public_track_ids: dict[int, int] = {}
    track_first: dict[int, tuple[int, float, float]] = {}
    track_last: dict[int, tuple[int, float, float]] = {}
    track_observation_counts: Counter[int] = Counter()
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=args.trail_length))
    last_seen: dict[int, int] = {}
    wall_start = time.perf_counter()

    config = RunConfig(
        video=str(video_path),
        backend=args.backend,
        model=args.model,
        start_seconds=args.start,
        duration_seconds=args.duration,
        stride=args.stride,
        mode=args.mode,
        tile_size=args.tile_size,
        overlap=args.overlap,
        tile_merge=args.tile_merge,
        image_size=args.image_size,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        track_high_confidence=args.track_high_confidence,
        track_buffer=args.track_buffer,
        device=args.device,
        fp16=args.fp16 and args.device != "cpu",
        roi_config=None if args.no_roi else args.roi_config,
        tracker=args.tracker,
    )

    csv_file = tracks_csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        (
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
        )
    )

    try:
        while source_frame < end_frame:
            ok, frame = capture.read()
            if not ok:
                break
            if (source_frame - start_frame) % args.stride:
                source_frame += 1
                continue

            detections = detector.detect(
                frame,
                args.mode,
                args.tile_size,
                args.overlap,
                args.tile_merge,
                roi_polygons,
            )
            tracks = compact_track_ids(
                smooth_track_classes(
                    update_tracker(tracker, detections, frame, detector.names), class_scores
                ),
                public_track_ids,
            )
            processed_frames += 1

            for track in tracks:
                class_name = detector.names.get(track.class_id, str(track.class_id))
                unique_ids.add(track.track_id)
                track_classes[track.track_id] = class_name
                class_observations[class_name] += 1
                last_seen[track.track_id] = processed_frames
                center_x = (track.x1 + track.x2) / 2.0
                center_y = (track.y1 + track.y2) / 2.0
                ground_point = (center_x, track.y2)
                track_first.setdefault(track.track_id, (source_frame, *ground_point))
                track_last[track.track_id] = (source_frame, *ground_point)
                track_observation_counts[track.track_id] += 1
                csv_writer.writerow(
                    (
                        video_path.name,
                        source_frame,
                        processed_frames,
                        f"{source_frame / source_fps:.3f}",
                        track.track_id,
                        track.class_id,
                        class_name,
                        f"{track.confidence:.5f}",
                        f"{track.x1:.2f}",
                        f"{track.y1:.2f}",
                        f"{track.x2:.2f}",
                        f"{track.y2:.2f}",
                        f"{center_x:.2f}",
                        f"{center_y:.2f}",
                        f"{center_x:.2f}",
                        f"{track.y2:.2f}",
                    )
                )

            stale_ids = [
                track_id
                for track_id, seen_at in last_seen.items()
                if processed_frames - seen_at > args.track_buffer * 2
            ]
            for track_id in stale_ids:
                trails.pop(track_id, None)
                last_seen.pop(track_id, None)

            elapsed = max(time.perf_counter() - wall_start, 1e-6)
            annotated = draw_output(
                frame=frame,
                tracks=tracks,
                names=detector.names,
                trails=trails,
                time_seconds=source_frame / source_fps,
                processed_fps=processed_frames / elapsed,
                unique_tracks=len(unique_ids),
                preview_width=args.preview_width,
                roi_polygons=roi_polygons,
                show_roi=args.show_roi,
            )
            if writer is None:
                output_height, output_width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps / args.stride,
                    (output_width, output_height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"OpenCV could not create {output_video_path}")
            writer.write(annotated)

            if processed_frames == 1 or processed_frames % args.progress_every == 0:
                print(
                    f"frame={source_frame} time={source_frame / source_fps:.2f}s "
                    f"detections={len(detections)} active={len(tracks)} "
                    f"unique={len(unique_ids)} analysis_fps={processed_frames / elapsed:.2f}",
                    flush=True,
                )
            source_frame += 1
    finally:
        csv_file.close()
        capture.release()
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - wall_start
    with track_summaries_path.open("w", newline="", encoding="utf-8") as summary_file:
        track_writer = csv.writer(summary_file)
        track_writer.writerow(
            (
                "track_id",
                "class_name",
                "first_source_frame",
                "first_time_seconds",
                "first_ground_x",
                "first_ground_y",
                "last_source_frame",
                "last_time_seconds",
                "last_ground_x",
                "last_ground_y",
                "duration_seconds",
                "observations",
            )
        )
        for track_id in sorted(track_first):
            first_frame, first_x, first_y = track_first[track_id]
            last_frame, last_x, last_y = track_last[track_id]
            track_writer.writerow(
                (
                    track_id,
                    track_classes[track_id],
                    first_frame,
                    f"{first_frame / source_fps:.3f}",
                    f"{first_x:.2f}",
                    f"{first_y:.2f}",
                    last_frame,
                    f"{last_frame / source_fps:.3f}",
                    f"{last_x:.2f}",
                    f"{last_y:.2f}",
                    f"{(last_frame - first_frame) / source_fps:.3f}",
                    track_observation_counts[track_id],
                )
            )
    summary: dict[str, object] = {
        "config": asdict(config),
        "source": {
            "fps": source_fps,
            "total_frames": total_frames,
            "start_frame": start_frame,
            "end_frame": source_frame,
        },
        "results": {
            "processed_frames": processed_frames,
            "elapsed_seconds": round(elapsed, 3),
            "analysis_fps": round(processed_frames / elapsed, 3) if elapsed else 0.0,
            "unique_tracks": len(unique_ids),
            "unique_tracks_by_class": dict(sorted(Counter(track_classes.values()).items())),
            "track_observations_by_class": dict(sorted(class_observations.items())),
        },
        "outputs": {
            "video": str(output_video_path),
            "tracks_csv": str(tracks_csv_path),
            "track_summaries_csv": str(track_summaries_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["results"], indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quality-focused road-user detection and tracking for challenge Level 1."
    )
    parser.add_argument("video", help="Path to an input video")
    parser.add_argument(
        "--backend",
        choices=("ultralytics", "ednet", "ednet-trt", "geotrax"),
        default="ultralytics",
        help="Detector implementation",
    )
    parser.add_argument("--model", default="yolo26m.pt", help="Detector weights")
    parser.add_argument("--start", type=float, default=120.0, help="Start time in seconds")
    parser.add_argument(
        "--duration", type=float, default=10.0, help="Seconds to analyze; use 0 for the remainder"
    )
    parser.add_argument("--stride", type=int, default=3, help="Process every Nth source frame")
    parser.add_argument("--mode", choices=("full", "tiled", "hybrid"), default="tiled")
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument(
        "--tile-merge",
        choices=("ownership", "nms"),
        default="ownership",
        help="Resolve overlapping tile predictions by unique ownership or global NMS",
    )
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.08)
    parser.add_argument("--track-high-confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument(
        "--tracker",
        choices=tuple(sorted(TRACKER_MAP)),
        default="fasttrack",
        help="Multi-object association method",
    )
    parser.add_argument("--max-detections", type=int, default=800)
    parser.add_argument("--trail-length", type=int, default=30)
    parser.add_argument("--preview-width", type=int, default=1920)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 inference; FP32 is faster on the tested GTX 1650",
    )
    parser.add_argument("--roi-config", default="configs/l1_rois.json")
    parser.add_argument("--no-roi", action="store_true", help="Disable preset road-region filtering")
    parser.add_argument("--show-roi", action="store_true", help="Draw ROI outlines on the preview")
    parser.add_argument("--output-dir", default="artifacts/l1/current")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.backend == "ednet-trt" and (
        args.mode != "tiled" or args.tile_size != args.image_size or args.fp16 or not args.device.isdecimal()
    ):
        parser.error("ednet-trt requires tiled FP32, equal tile/image sizes and a CUDA device index")
    if args.start < 0 or args.duration < 0:
        parser.error("--start and --duration must be non-negative")
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.tile_size < 320 or args.image_size < 320:
        parser.error("--tile-size and --image-size must be at least 320")
    if not 0 <= args.overlap < 0.75:
        parser.error("--overlap must be between 0 and 0.75")
    if not 0 < args.confidence < args.track_high_confidence < 1:
        parser.error("confidence must be below track-high-confidence and both must be between 0 and 1")
    if args.track_buffer < 1 or args.max_detections < 1:
        parser.error("--track-buffer and --max-detections must be positive")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    run(args)
