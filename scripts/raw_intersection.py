"""Reproduce the historical 720p registered cache, not the shared 4K workflow."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest
from video_intelligence.tracking.tiled import FastTrack


def generate(args):
    # This engine and padding are specific to the default Intersection recording.
    recording = L4Config.load().recording
    sys.path.append(str(args.runtime.resolve()))
    import tensorrt as trt

    from video_intelligence import l1

    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(args.video))

    def frame(f):
        ok, a = cap.read()
        if not ok or a.shape[:2] != (recording.height, recording.width):
            raise ValueError(f"Bad source frame {f}")
        return cv2.resize(a, (1280, 720), interpolation=cv2.INTER_AREA)

    cap.set(1, recording.reference)
    gray = cv2.cvtColor(frame(recording.reference), cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, 900, 0.01, 10)
    cap.set(1, 0)
    detector = l1.RoadUserDetector(
        "ednet-trt", str(args.engine), "0", 1280, 0.15, 0.5, 800, False
    )
    tracker = FastTrack()
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=False)
    stream = dest / "junction_full.jsonl"
    errors = []
    with stream.open("x") as fp:
        for f in range(0, recording.frames, recording.stride):
            b = frame(f)
            for _ in range(recording.stride - 1):
                cap.grab()
            p, status, _ = cv2.calcOpticalFlowPyrLK(
                gray, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), pts, None
            )
            valid = status.ravel().astype(bool)
            train = valid & (np.arange(len(pts)) % 4 != 0)
            test = valid & ~train
            h, inliers = cv2.estimateAffinePartial2D(
                p[train], pts[train], ransacReprojThreshold=1.5
            )
            if h is None or not test.any():
                raise ValueError(f"Registration failed at {f}")
            err = np.linalg.norm(cv2.transform(p[test], h) - pts[test], axis=2)
            errors.append([f, int(inliers.sum()), float(np.median(err))])
            # Preserve the original cache's JPEG quantization without writing 1996 files.
            ok, jpg = cv2.imencode(".jpg", cv2.warpAffine(b, h, (1280, 720)), [1, 92])
            if not ok:
                raise OSError(f)
            img = cv2.copyMakeBorder(
                cv2.imdecode(jpg, 1),
                280,
                280,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )
            d = detector.detect(img, "full", 1280, 0.2, "ownership", [])
            tracks = tracker.step(d, img)
            rows = [
                [
                    int(v.track_id),
                    l1.EDNET_CANONICAL_NAMES[v.class_id],
                    (v.x1 + v.x2) / 2,
                    (v.y1 + v.y2) / 2 - 280,
                ]
                for v in tracks
            ]
            print(json.dumps([f, rows]), file=fp)
            if f % 1200 == 0:
                print(f, flush=True)
    cap.release()
    import ultralytics

    manifest = {
        "video": digest(args.video),
        "engine": digest(args.engine),
        "tracks": digest(stream),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "torch": l1.torch.__version__,
        "trt": trt.__version__,
        "ultralytics": ultralytics.__version__,
        "gpu": l1.torch.cuda.get_device_name(0),
        "registration": errors,
    }
    (dest / "raw.json").write_text(json.dumps(manifest, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("artifacts/originals") / L4Config.load().recording.video,
    )
    parser.add_argument(
        "--engine",
        type=Path,
        default=Path(
            ".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine"
        ),
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        default=Path(".experiments/ednet-tensorrt-cpp/python-packages"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    generate(parser.parse_args())
