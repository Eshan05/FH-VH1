"""North-up L4 review of a shared Intersection run, without rerunning any level.

Pass the run directory containing analysis/ and dashboard/assets/frames/. Only
the clean camera JPEGs are used from the dashboard. No L3 event data is read.
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from video_intelligence.shared.level_config import DEFAULT_PROFILE, L4Config
from video_intelligence.shared.level_inputs import digest
from video_intelligence.shared.road_geometry import RoadGeometry, transform


WIDTH, HEIGHT = 1920, 1080
MAP, TOP, BOTTOM = 1380, 90, 1008
BG, PANEL, RULE = (23, 22, 18), (32, 31, 27), (66, 65, 59)
TEXT, DIM = (242, 247, 244), (174, 184, 178)
MINT, SKY, PINK, GOLD = (172, 244, 102), (255, 197, 91), (244, 152, 246), (51, 189, 255)
AA = cv2.LINE_AA


@lru_cache(None)
def font(size, bold):
    name = "seguisb.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


def read(path):
    return json.loads(path.read_bytes())


def features(path, road):
    # Inverse of RoadGeometry.ll, using the same local origin and Earth radius.
    scale = road.radius * np.array([np.cos(np.radians(road.origin[1])), 1])
    for item in read(path)["features"]:
        xy = np.radians(np.array(item["geometry"]["coordinates"]) - road.origin) * scale
        yield item["properties"], xy


def arm_names(road):
    center = road.en(road.core).mean(0)
    names = {}
    for k, arm in road.config.roads.items():
        x, y = road.en(road.regions[arm.inbound][:2]).mean(0) - center
        sector = round(np.arctan2(y, x) * 4 / np.pi) % 8
        names[k] = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")[sector]
    if len(set(names.values())) != len(names):
        return {k: k for k in names}
    return names


def head(view, pts, color):
    tip = pts[-1]
    behind = np.flatnonzero(np.linalg.norm(pts - tip, axis=1) > 12)
    if not len(behind):
        cv2.circle(view, tuple(tip), 5, BG, -1, AA)
        cv2.circle(view, tuple(tip), 3, color, -1, AA)
        return
    d = tip - pts[behind[-1]]
    d = d / np.linalg.norm(d)
    side = np.array([-d[1], d[0]])
    base = tip - 15 * d
    arrow = np.rint([tip, base + 6 * side, base - 6 * side]).astype("int32")
    cv2.polylines(view, [arrow], True, BG, 3, AA)
    cv2.fillConvexPoly(view, arrow, color, AA)


class MapReview:
    def __init__(self, root):
        run = root / "analysis"
        net = run / "l4"
        self.frames = root / "dashboard/assets/frames"
        self.images = read(root / "screens/source-frames.json")
        meta = read(run / "run.json")
        config = L4Config.load()
        road = RoadGeometry(config)
        self.r = r = config.recording
        self.names = arm_names(road)
        self.location = read(DEFAULT_PROFILE)["location"]
        for key, path in [("profile", DEFAULT_PROFILE), ("geometry", config.geometry),
                          ("transforms.txt", run / "transforms.txt"), ("l4/bindings.csv", net / "bindings.csv")]:
            if digest(path) != meta["sha256"][key]:
                raise ValueError(f"Run mismatch: {key}")
        self.ticks = range(meta["first_frame"], meta["last_frame"] + 1, r.stride)
        self.fps = Fraction(r.nominal_fps, r.stride) / Fraction(str(r.seconds_per_nominal_second))
        matrices = np.loadtxt(run / "transforms.txt", delimiter=",", ndmin=2)
        self.poses = {int(row[0]): row[1:].reshape(3, 3) for row in matrices}
        if list(self.poses) != list(self.ticks) or len(self.ticks) != meta["samples"]:
            raise ValueError("Inconsistent sampled frame clock")
        shapes = list(features(net / "geometry.geojson", road))
        paths = list(features(net / "movements.geojson", road))
        spans = list(features(net / "queues.geojson", road))
        bounds = np.vstack([line for _, line in shapes + paths + spans])
        box = np.array([MAP, BOTTOM - TOP])
        self.scale = px = np.min((box - [112, 84]) / np.ptp(bounds, axis=0))
        center = (bounds.max(0) + bounds.min(0)) / 2
        screen = np.diag([px, -px, 1.0])
        screen[:2, 2] = box / 2 - [px, -px] * center
        self.project = screen @ road.geo @ np.diag([1 / r.scale, 1 / r.scale, 1])

        def pixels(xy):
            return np.rint(transform(screen, xy)).astype("int32")

        self.outlines = [pixels(line) for p, line in shapes if p["role"] == "corridor"]
        self.axes = [pixels(line) for p, line in shapes if p["role"] == "estimated_band"]
        self.ends = {}
        junction = pixels(road.en(road.core)).mean(0)
        for k, arm in config.roads.items():
            cross = np.vstack([road.regions[arm.inbound][:2], road.regions[arm.outbound][2:]])
            end = pixels(road.en(cross)).mean(0)
            ux, uy = (end - junction) / np.linalg.norm(end - junction)
            offset = np.array([uy, -ux]) * 138 if abs(ux) > abs(uy) else [144, 0]
            self.ends[self.names[k]] = np.rint(end + offset).astype(int)
        self.region_names = {
            region: self.names[k] + (" inbound" if region == config.roads[k].inbound else " outbound")
            for region, k in road.arm_by_region.items()
        }
        # Feather only the camera backdrop. Paths, axes and spans are unmodified.
        mask = np.zeros((BOTTOM - TOP, MAP), np.uint8)
        for poly in self.outlines + [pixels(road.en(road.core))]:
            cv2.fillConvexPoly(mask, poly, 255)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
        fade = np.clip(1 - dist / (px * 18), 0, 1) ** 2
        self.light = cv2.merge([np.uint8(fade * 172)] * 3)
        self.journeys = defaultdict(list)
        self.routes = Counter()
        self.segments = defaultdict(list)
        self.members = defaultdict(dict)
        self.occupancy = defaultdict(Counter)
        self.bands = {}
        titles = {"cap": "end stripe", "paint": "stripe", "stream": "streams", "side": "road half"}
        with (net / "band_metrics.csv").open(newline="") as fp:
            for row in csv.DictReader(fp):
                key, _ = row["band"].rsplit("/", 1)
                region = config.band_regions[row["band"]]
                arm = road.arm_by_region[region]
                direction = "in" if region == config.roads[arm].inbound else "out"
                section = key.split("/")[-1].rstrip("0123456789")
                self.bands[key] = f"{self.names[arm]} {direction}  /  {titles.get(section, section)}"

        # The inset shows one actual full journey; the large map uses only its prefix.
        self.inset = np.full((276, 416, 3), BG, np.uint8)
        for ring in self.outlines + [pixels(road.en(road.core))]:
            cv2.fillConvexPoly(self.inset, np.rint(ring * .30).astype("int32"), RULE, AA)
        self.paths = {}
        self.fading = defaultdict(list)
        for p, xy in paths:
            route = self.names[p["source"]], self.names[p["target"]]
            self.routes[route] += 1
            pts = pixels(xy)
            ticks = range(p["first"], p["last"] + 1, r.stride)
            if len(ticks) != len(pts) or ticks[-1] != p["last"]:
                raise ValueError(f"Noncontiguous journey {p['id']}")
            key = p["id"], p["first"]
            self.paths[key] = np.rint(pts * .30).astype("int32")
            for i, f in enumerate(ticks):
                self.journeys[f].append((route, key, pts[:i+1]))
            for step in range(1, r.speed_ticks):
                self.fading[p["last"] + r.stride * step].append((route, pts, 1 - step / r.speed_ticks))
        self.colors = {route: (MINT, SKY)[j] if j < 2 else PINK
                       for j, (route, _) in enumerate(self.routes.most_common())}
        # Keep the example until its last observation. Rotate between routes
        # when possible, without removing any active journey from the main map.
        self.examples = {}
        shown = Counter()
        choice = None
        for f in self.ticks:
            current = {key: (route, pts) for route, key, pts in self.journeys[f]}
            if choice not in current:
                options = [(shown[route], key[1], key) for key, (route, pts) in current.items()
                           if len(self.paths[key]) - len(pts) >= 4 * r.speed_ticks]
                if not options:
                    continue
                choice = min(options)[2]
                shown[current[choice][0]] += 1
            self.examples[f] = choice, *current[choice]
        with (net / "bindings.csv").open(newline="") as fp:
            for row in csv.DictReader(fp):
                f = int(row["frame"])
                if row["band"] != "unresolved":
                    self.occupancy[f][row["band"]] += 1
                if row["queue"]:
                    pt = [float(row["east"]), float(row["north"])]
                    self.members[f][int(row["id"])] = (row["queue"], pixels([pt])[0])
        for p, xy in spans:
            f = p["frame"]
            length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
            if abs(length - p["estimated_m"]) > 0.01 or any(
                self.members[f][k][0] != p["arm"] for k in p["ids"]
            ):
                raise ValueError(f"Queue trace mismatch: {f}")
            self.segments[f].append((pixels(xy), p["estimated_m"]))
        summary = read(net / "l4_summary.json")
        if (len(paths), len(spans), sum(c.total() for c in self.occupancy.values())) != (
            summary["journeys"], summary["spans"], summary["assigned"]
        ):
            raise ValueError("L4 layers disagree with their summary")

    def render(self, f):
        source = self.frames / f"{f}.jpg"
        if digest(source) != self.images[str(f)]:
            raise ValueError(f"Wrong clean camera frame: {f}")
        photo = cv2.imread(str(source))
        resize = np.diag([self.r.width / photo.shape[1], self.r.height / photo.shape[0], 1])
        warp = self.project @ self.poses[f] @ resize
        canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        canvas[:, MAP:] = PANEL
        view = canvas[TOP:BOTTOM, :MAP]
        raw = cv2.warpPerspective(photo, warp, (MAP, BOTTOM - TOP))
        cv2.add(view, cv2.multiply(raw, self.light, scale=1/255), dst=view)
        cv2.polylines(view, self.outlines, True, (159, 167, 153), 1, AA)
        cv2.polylines(view, self.axes, False, (126, 139, 129), 1, AA)

        active = self.journeys[f]
        for route, path, alpha in self.fading[f]:
            x, y, w, h = cv2.boundingRect(path)
            crop = view[y:y+h, x:x+w]
            faded = crop.copy()
            cv2.polylines(faded, [path - [x, y]], False, self.colors[route], 2, AA)
            cv2.addWeighted(crop, 1-alpha, faded, alpha, 0, dst=crop)
        for _, _, path in active:
            cv2.polylines(view, [path], False, BG, 5, AA)
        for route, _, path in active:
            cv2.polylines(view, [path], False, self.colors[route], 2, AA)
        for route, _, path in active:
            head(view, path, self.colors[route])
        for line, _ in self.segments[f]:
            cv2.polylines(view, [line], False, BG, 10, AA)
            cv2.polylines(view, [line], False, GOLD, 6, AA)
            for p in line[[0, -1]]:
                cv2.circle(view, tuple(p), 9, GOLD, 2, AA)
        for _, point in self.members[f].values():
            cv2.circle(view, tuple(point), 7, BG, -1, AA)
            cv2.circle(view, tuple(point), 5, GOLD, -1, AA)
        example = self.examples.get(f)
        if example:
            key, chosen, partial = example
            inset = self.inset.copy()
            points = self.paths[key]
            cv2.polylines(inset, [points], False, DIM, 2, AA)
            cv2.polylines(inset, [points[:len(partial)]], False, self.colors[chosen], 3, AA)
            cv2.circle(inset, tuple(points[len(partial)-1]), 6, TEXT, -1, AA)
            cv2.circle(view, tuple(partial[-1]), 14, BG, 5, AA)
            cv2.circle(view, tuple(partial[-1]), 14, TEXT, 2, AA)
            view[495:771, 40:456] = inset

        for y in (TOP, BOTTOM):
            cv2.line(canvas, (0, y), (WIDTH, y), RULE, 1)
        cv2.line(canvas, (MAP, 0), (MAP, HEIGHT), RULE, 1)
        for y in (500, 800):
            cv2.line(canvas, (1412, y), (1888, y), RULE, 1)
        cv2.arrowedLine(canvas, (1310, 222), (1310, 164), TEXT, 3, AA, tipLength=0.24)
        scale_end = 56 + round(20 * self.scale)
        cv2.line(canvas, (56, 942), (scale_end, 942), DIM, 2)
        for x in (56, scale_end):
            cv2.line(canvas, (x, 934), (x, 944), DIM, 2)
        for y, (route, _) in enumerate(self.routes.most_common()):
            cv2.line(canvas, (1414, 165 + y*41), (1441, 165 + y*41), self.colors[route], 4, AA)

        # Segoe UI labels follow the existing offline network review's BGR palette.
        img = Image.fromarray(canvas)
        pen = ImageDraw.Draw(img)

        def label(x, y, s, size=23, color=TEXT, align="lm", bold=False):
            face = font(size, bold)
            box = pen.textbbox((x, y), str(s), font=face, anchor=align)
            if not (0 <= box[0] < box[2] <= WIDTH and 0 <= box[1] < box[3] <= HEIGHT):
                raise ValueError(f"Clipped label {s}")
            pen.text((x, y), str(s), color, font=face, anchor=align)

        sec = f * self.r.seconds_per_nominal_second / self.r.nominal_fps
        label(44, 42, "L4", 32, MINT, bold=True)
        label(111, 42, "Road network", 34, bold=True)
        label(382, 44, self.location, 23, DIM)
        label(1134, 44, f"Frame {f:,}", 22, DIM, "rm")
        label(1336, 41, f"{int(sec//60):02}:{sec%60:05.2f}", 33, TEXT, "rm", True)
        label(1310, 135, "N", 22, TEXT, "mm", True)
        for name, (x, y) in self.ends.items():
            label(x, TOP+y, name, 23, TEXT, "mm", True)
        if example:
            label(56, 565, f"Journey #{key[0]}", 24, TEXT, bold=True)
            label(422, 565, "  \u2192  ".join(chosen), 24, self.colors[chosen], "rm", True)
        label(56, 909, "20 m", 21, DIM)
        noun = "journey" if len(active) == 1 else "journeys"
        label(44, 1041, f"{len(active)} active {noun}", 23, TEXT, bold=True)
        label(282, 1041, "North up   /   Projected vehicle centres", 20, DIM)
        label(1336, 1041, "Estimated geometry  /  OpenStreetMap contributors, ODbL", 19, DIM, "rm")

        label(1412, 43, "Desire lines", 31, bold=True)
        label(1888, 43, f"{self.routes.total()} journeys", 24, TEXT, "rm")
        label(1458, 119, "Route", 20, DIM)
        label(1740, 119, "Active", 20, DIM, "rm")
        label(1888, 119, "Full clip", 20, DIM, "rm")
        counts = Counter(k for k, _, _ in active)
        for i, (route, total) in enumerate(self.routes.most_common()):
            y = 165 + i * 41
            label(1458, y, "  \u2192  ".join(route), 24)
            label(1740, y, counts[route], 25, self.colors[route] if counts[route] else DIM, "rm", True)
            label(1888, y, total, 25, TEXT, "rm")
        label(1412, 542, "Road sections", 27, bold=True)
        label(1888, 542, "Assigned now", 21, DIM, "rm")
        label(1412, 587, "Estimated section", 20, DIM)
        label(1740, 587, "Divider side", 20, DIM, "rm")
        label(1888, 587, "Kerb side", 20, DIM, "rm")
        for i, (key, name) in enumerate(self.bands.items()):
            y = 626 + i * 35
            label(1412, y, name, 22)
            for side, x in (("median", 1740), ("outer", 1888)):
                label(x, y, self.occupancy[f][key + "/" + side], 23, TEXT, "rm")
        label(1412, 842, "Queue extent", 27, GOLD, bold=True)
        areas = {self.region_names[k] for k, _ in self.members[f].values()}
        if areas:
            label(1888, 842, next(iter(areas)) if len(areas) == 1 else f"{len(areas)} arms", 22, GOLD, "rm")
        label(1412, 895, "Vehicles flagged", 21, DIM)
        label(1888, 895, "Longest span (est.)", 21, DIM, "rm")
        label(1412, 953, len(self.members[f]), 42, GOLD, bold=True)
        longest = max((d for _, d in self.segments[f]), default=None)
        label(1888, 953, f"{longest:.1f} m" if longest else "No span", 37, GOLD if longest else DIM, "rm", True)
        label(1412, 1041, "Centre to centre, not bumper to bumper", 20, DIM)
        return np.asarray(img)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(2)
    review = MapReview(args.run)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    command = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(review.fps), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-threads", "3", "-crf", "17",
        "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for i, f in enumerate(review.ticks):
            pipe.stdin.write(review.render(f).tobytes())
            if (i + 1) % 250 == 0:
                print(f"{i+1}/{len(review.ticks)}", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Map video encoding failed")
    print(f"{len(review.ticks)} frames, {review.routes.total()} observed journeys")


if __name__ == "__main__":
    main()
