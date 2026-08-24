"""Plan historical L1/L2 experiments. Only --run executes the selected dependency graph."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ED = ".experiments/EDNet/pretrained"
GEO = ".experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt"
TRACKERS = ("bytetrack", "fasttrack", "ocsort", "tracktrack", "botsort", "deepocsort")


def catalogue():
    jobs = {}

    def add(name, command):
        if name in jobs:
            raise ValueError(name)
        jobs[name] = command.split()

    def track(
        name,
        scene="intersection",
        duration=1,
        model="ednet",
        tracker="fasttrack",
        mode="tiled",
        tile=1280,
        extra="",
        start=120,
    ):
        if model in ("ednet", "geotrax"):
            weight = GEO if model == "geotrax" else f"{ED}/medium.pt"
            detector = f"--backend {model} --model {weight} --confidence 0.15 --track-high-confidence 0.35"
        else:
            detector = (
                f"--model {model}.pt --confidence 0.08 --track-high-confidence 0.25"
            )
        add(
            name,
            f"python main.py :{scene} --start {start} --duration {duration} --stride {1 if duration < 1 else 6} "
            f"{detector} --tracker {tracker} --mode {mode} --tile-size {tile} --image-size {1920 if model == 'geotrax' else 1280} "
            f"{extra} --output-dir @self",
        )
        add(name + "-audit", f"python -m scripts.analyze_tracks @{name}/tracks.csv")

    for scene in ("intersection", "multi"):
        for sec in (0, 120, 240):
            scale = "-q:v 2" if sec == 120 else "-vf scale=1920:-2"
            add(
                f"{scene}-{sec}",
                f"ffmpeg -v error -ss {sec} -i :{scene} -frames:v 1 {scale} -update 1 @self/frame.jpg",
            )
        add(scene + "-srt", f"ffmpeg -v error -i :{scene} -map 0:s:0 @self/flight.srt")
        track(
            scene + "-tiled",
            scene,
            model="yolo26s",
            tracker="bytetrack",
            extra="--no-roi",
        )
        track(scene + "-roi", scene, model="yolo26s", tracker="bytetrack")
        track(scene + "-mask", scene, 0.01, "yolo26m", mode="full", extra="--show-roi")
        track(scene + "-unmasked", scene, 0.01, extra="--no-roi")
        track(scene + "-masked", scene, 0.01)
        track(scene + "-30", scene, 30, extra="--trail-length 30")
        add(scene + "-sizes", f"python :audit sizes @{scene}-30/tracks.csv")
        add(
            scene + "-baseline",
            f"python -m video_intelligence.l2 @{scene}-30/tracks.csv @{scene}-srt/flight.srt --output-dir @self",
        )

    for model, flags in {
        "n": "imgsz=1280 iou=0.60 half=True",
        "n-obb": "imgsz=1024 iou=0.50",
        "s": "imgsz=1280 iou=0.60",
        "m": "imgsz=1280 classes=0,1,2,3,5,7",
        "l": "imgsz=1280 classes=0,1,2,3,5,7",
    }.items():
        add(
            "smoke-" + model,
            f"yolo predict model=yolo26{model}.pt source=@intersection-120/frame.jpg {flags} conf=0.10 device=0 save=True project=@self name=prediction",
        )
    for mode, precision in (("hybrid", "fp16"), ("full", "fp16"), ("full", "fp32")):
        track(
            mode + "-" + precision,
            model="yolo26s",
            tracker="bytetrack",
            mode=mode,
            extra="--no-roi" + (" --fp16" if precision == "fp16" else ""),
        )
    for tracker in TRACKERS:
        track("yolo-" + tracker, duration=3, model="yolo26s", tracker=tracker)
    track("yolo-m", model="yolo26m")
    track("yolo-m-multi", "multi", 0.01, "yolo26m")
    add(
        "rfdetr",
        "python -m scripts.benchmark_rfdetr @intersection-120/frame.jpg --variant small --image-size 512 --confidence 0.08 --output-dir @self",
    )
    for size, mode, scene in (
        ("medium", "full", "intersection"),
        ("medium", "tiled", "multi"),
        *((s, "tiled", "intersection") for s in ("medium", "big", "large")),
    ):
        video = "Multi_Road" if scene == "multi" else "Intersection"
        add(
            f"ed-{size}-{mode}-{scene}",
            f"python -m scripts.benchmark_ednet @{scene}-120/frame.jpg --weights {ED}/{size}.pt "
            f"--mode {mode} --image-size 1280 --confidence {0.15 if mode == 'full' else 0.25} --video-name {video}_Merged.MP4 --output-dir @self",
        )
    for tracker in ("bytetrack", "fasttrack"):
        track("ed-" + tracker, duration=3, tracker=tracker)
    track("canonical")
    track("multi-zoom", "multi", 0.01, tile=640)
    track("multi-zoom-nms", "multi", 0.01, tile=640, extra="--tile-merge nms")
    track("lifecycle", duration=0.01, model="yolo26m", mode="full")
    track(
        "tight",
        duration=0.01,
        extra="--roi-config configs/l1_rois_tight.json --show-roi",
    )
    for trail in (60, 30):
        track(f"frontier-{trail}", duration=10, extra=f"--trail-length {trail}")
    track("ed-frame", duration=0.04)
    track("geo-frame", duration=0.04, model="geotrax", tile=1920)
    track("late", duration=30, start=330)

    add(
        "geo-clip",
        "ffmpeg -v error -ss 120 -i :intersection -t 5 -map 0:v:0 -c copy @self/clip.mp4",
    )
    for name, flags in {
        "native": "--cut-frame-right 30 --no-sahi",
        "sahi": "--cut-frame-right 1 --sahi --set extraction.stabilize=false",
        "sahi-save": "--cut-frame-right 1 --sahi --set extraction.stabilize=false --set extraction.min_track_length=1",
        "transforms": "--cut-frame-left 3596 --cut-frame-right 4495 --no-sahi",
        "late": "--cut-frame-left 9890 --cut-frame-right 10789 --no-sahi",
        "late-stride": "--cut-frame-left 9890 --cut-frame-right 10789 --no-sahi --set ultralytics.vid_stride=6",
    }.items():
        source = (
            ":intersection" if "--cut-frame-left" in flags else "@geo-clip/clip.mp4"
        )
        add(
            "geo-" + name,
            f":geo extract {source} --model {GEO} --classes 0 1 2 3 --conf 0.25 {flags} --set ultralytics.device=0 --output-folder @self",
        )
    add(
        "geo-preview",
        f":geo visualize @geo-clip/clip.mp4 --output-folder @geo-native --model {GEO} --save --no-show --viz-mode 0 --cut-frame-right 30 --show-conf --show-class-names --hide-speed",
    )
    add(
        "ground",
        "python -m scripts.measure_ground @intersection-srt/flight.srt --time 119.987 --source-frame 3596 --point 1920,1080 --point 2560,1080",
    )
    add(
        "stabilized",
        "python -m video_intelligence.l2 @intersection-30/tracks.csv @intersection-srt/flight.srt --stabilization-transforms @geo-transforms/Intersection_Merged_vid_transf.txt --output-dir @self",
    )
    add("compare", "python :audit compare @intersection-baseline @stabilized")
    for name in ("intersection-baseline", "multi-baseline", "stabilized"):
        add(name + "-sweep", f"python :audit sweep @{name}")
    for size, count, samples, minimum in (("audit", 16, 2, 8), ("full", 60, 3, 20)):
        add(
            "crops-" + size,
            f"python -m scripts.extract_track_crops :intersection @intersection-30/tracks.csv --max-tracks {count} --samples-per-track {samples} --min-observations {minimum} --min-frame-gap 60 --output-dir @self",
        )
        add(
            "colors-" + size,
            f"python -m scripts.classify_track_colors @crops-{size}/crop_index.csv --output-dir @self",
        )
    for name, source, limit in (
        ("baseline", "intersection-baseline", 24),
        ("stable", "stabilized", 24),
        ("all", "stabilized", 999),
        ("multi", "multi-baseline", 999),
    ):
        multi = name == "multi"
        attrs = "" if multi else "@colors-full/track_attributes.csv"
        add(
            "demo-" + name,
            f"python -m scripts.render_l2_demo :{'multi' if multi else 'intersection'} @{source}/kinematics.csv {attrs} --max-tracks {limit} --width 1920 --fps 5 {'--duration 10' if multi else ''} --output @self/demo.mp4",
        )
    add("osm", "python -m scripts.summarize_osm :osm --output-dir @self")
    add(
        "alignment",
        "python -m scripts.validate_osm_alignment @stabilized/kinematics.csv @osm/roads.geojson --road-types primary tertiary --output @self/alignment.json",
    )
    add(
        "alignment-residential",
        "python -m scripts.validate_osm_alignment @stabilized/kinematics.csv @osm/roads.geojson --road-types primary tertiary residential --output @self/alignment.json",
    )
    add("sift", "python :audit sift :satellite :intersection @self")
    return jobs


def plan(jobs, selected, root, inputs):
    ordered = {}
    visiting = set()

    def visit(name):
        if name in ordered:
            return
        if name in visiting:
            raise ValueError(f"Circular dependency: {name}")
        visiting.add(name)
        argv = []
        for token in jobs[name]:
            key, sep, value = token.partition("=")
            if not sep:
                value = key
            if value.startswith("@"):
                dep, _, file = value[1:].partition("/")
                if dep != "self":
                    visit(dep)
                value = str(root / (name if dep == "self" else dep) / file)
            elif value.startswith(":"):
                value = str(inputs[value[1:]])
            argv.append((key + sep if sep else "") + value)
        if argv[0] == "python":
            argv[0] = sys.executable
        if argv[0] == "yolo":
            cli = Path(sys.executable).with_name(
                "yolo.exe" if sys.platform == "win32" else "yolo"
            )
            if cli.is_file():
                argv[0] = str(cli)
        visiting.remove(name)
        ordered[name] = argv

    for name in selected:
        visit(name)
    return ordered


def main():
    jobs = catalogue()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*")
    parser.add_argument("--videos", type=Path, default=ROOT / "artifacts/originals")
    parser.add_argument("--geo", default="geotrax")
    parser.add_argument(
        "--osm", type=Path, default=ROOT / "artifacts/l2/osm/radha_chowk.osm.json"
    )
    parser.add_argument(
        "--satellite", type=Path, default=ROOT / "artifacts/l2/audit/map.png"
    )
    parser.add_argument("--run", metavar="NEW_NAME")
    args = parser.parse_args()
    if not args.jobs:
        print("\n".join(jobs))
        return
    if unknown := set(args.jobs) - jobs.keys():
        parser.error(f"Unknown jobs: {sorted(unknown)}")
    if args.run is not None and (
        not args.run or Path(args.run).name != args.run or args.run == ".."
    ):
        parser.error("Use one new directory name")
    root = ROOT / "artifacts/l1-l2" / (args.run or "PLAN")
    inputs = {
        "intersection": args.videos.resolve() / "Intersection_Merged.MP4",
        "multi": args.videos.resolve() / "Multi_Road_Merged.MP4",
        "geo": args.geo,
        "audit": HERE / "audit.py",
        "osm": args.osm.resolve(),
        "satellite": args.satellite.resolve(),
    }
    steps = plan(jobs, args.jobs, root, inputs)
    print(json.dumps(steps, indent=2), flush=True)
    if args.run:
        for key in ("osm", "satellite", "intersection", "multi"):
            if (
                any(str(inputs[key]) in cmd for cmd in steps.values())
                and not inputs[key].is_file()
            ):
                parser.error(f"Missing {key}: {inputs[key]}")
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_text(json.dumps(steps, indent=2), encoding="utf-8")
        for name, cmd in steps.items():
            folder = root / name
            folder.mkdir()
            print(name, flush=True)
            with (folder / "stdout.txt").open("wb") as log:
                subprocess.run(cmd, cwd=ROOT, check=True, stdout=log)


if __name__ == "__main__":
    main()
