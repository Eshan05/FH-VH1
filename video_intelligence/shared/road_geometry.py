"""Projected road network for a single replay. Region keys are opaque identifiers."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from .level_config import L4Config


@dataclass(frozen=True)
class Band:
    key: str
    axis: np.ndarray
    ring: np.ndarray
    region: str


class Position(NamedTuple):
    frame: int
    xy: np.ndarray
    arm: str
    direction: str


class Binding(NamedTuple):
    arm: str
    direction: str
    band: str
    correction: tuple[str, str] | None = None


def transform(h, p):
    return cv2.perspectiveTransform(np.asarray(p, float).reshape(1, -1, 2), h)[0]


def inside(p, xy):
    return cv2.pointPolygonTest(p, tuple(map(float, xy)), False) >= 0


class RoadGeometry:
    def __init__(self, config: L4Config):
        self.config = config
        raw = json.loads(config.geometry.read_text(encoding="utf-8"))
        self.geo = np.array(raw["T"], float) @ np.diag(
            [config.recording.scale, config.recording.scale, 1.0]
        )
        self.origin = np.array(raw["origin"], float)
        self.radius = raw["radius"]
        self.regions = {k: np.float32(p) for k, p in raw["arms"].items()}
        self.arm_by_region = {
            region: name
            for name, road in config.roads.items()
            for region in (road.inbound, road.outbound)
        }
        if (
            len(self.arm_by_region) != 2 * len(config.roads)
            or self.arm_by_region.keys() != self.regions.keys()
        ):
            raise ValueError(
                "Each calibrated region needs exactly one road and direction"
            )
        if any(
            p.shape != (4, 2) or not np.isfinite(p).all() or not cv2.isContourConvex(p)
            for p in self.regions.values()
        ):
            raise ValueError("Expected convex quadrilateral road regions")
        if (
            self.geo.shape != (3, 3)
            or not np.isfinite(self.geo).all()
            or np.linalg.matrix_rank(self.geo) != 3
            or self.origin.shape != (2,)
            or not np.isfinite(self.origin).all()
            or not np.isfinite(self.radius)
            or self.radius <= 0
        ):
            raise ValueError("Invalid road projection")
        keys = [b["key"] for b in raw["bands"]]
        if (
            len(set(keys)) != len(keys)
            or set(keys) != config.band_regions.keys()
            or not set(config.band_regions.values()) <= self.regions.keys()
        ):
            raise ValueError("Each calibrated band needs a valid region")
        self.bands = [
            Band(
                b["key"],
                np.array(b["axis"], float),
                np.float32(b["ring"]),
                config.band_regions[b["key"]],
            )
            for b in raw["bands"]
        ]
        for band in self.bands:
            if (
                band.axis.ndim != 2
                or band.axis.shape[1] != 2
                or len(band.axis) < 2
                or band.ring.ndim != 2
                or band.ring.shape[1] != 2
                or len(band.ring) < 3
                or not np.isfinite(band.ring).all()
                or not np.isfinite(band.axis).all()
            ):
                raise ValueError(f"Invalid axis or polygon for band {band.key}")
        inbound = {r.inbound for r in config.roads.values()}
        self.incoming = {
            k: np.array(p, float) for k, p in raw["arms"].items() if k in inbound
        }
        self.core = cv2.convexHull(
            np.float32(
                [
                    point
                    for key, p in self.regions.items()
                    for point in (p[2:] if key in inbound else p[:2])
                ]
            )
        )
        self.directions = {}
        for name, road in config.roads.items():
            p = self.regions[road.inbound]
            axis = p[2:].mean(0) - p[:2].mean(0)
            self.directions[name] = axis / np.linalg.norm(axis)

    def ll(self, xy):
        return np.round(
            np.degrees(
                np.asarray(xy) / self.radius / [np.cos(np.radians(self.origin[1])), 1]
            )
            + self.origin,
            8,
        )

    def en(self, points):
        return transform(self.geo, points)

    def queue_axis(self, region: str) -> np.ndarray:
        """Stop at the corridor end unless a surveyed continuation is configured."""
        near, far = self.en(self.regions[region]).reshape(2, 2, 2).mean(1)
        dest = self.config.roads[self.arm_by_region[region]].continue_to
        if dest is None:
            return np.array([near, far])
        exit_region = self.config.roads[dest].outbound
        return np.array([near, far, self.en(self.regions[exit_region][:2]).mean(0)])

    def bind(
        self, xy: np.ndarray, ground: np.ndarray, history: Sequence[Position], kind: str
    ) -> Binding:
        spatial = next((k for k, p in self.regions.items() if inside(p, xy)), None)
        matched = [b for b in self.bands if inside(b.ring, ground)]
        region = spatial or (matched[0].region if matched else None)
        if region is None:
            return Binding(
                "junction" if inside(self.core, xy) else "outside",
                "unknown",
                "unresolved",
            )
        arm = self.arm_by_region[region]
        if kind == "person":
            return Binding(arm, "unknown", "unresolved")
        # Infer travel independently of which side of the survey polygon was hit.
        move = "unknown"
        recent = [v for v in history if v.arm == arm]
        if recent:
            delta = xy - recent[0].xy
            s = delta @ self.directions[arm]
            norm = np.linalg.norm(delta)
            if (
                abs(s) >= self.config.direction_px
                and abs(s) > self.config.direction_cos * norm
            ):
                move = "in" if s > 0 else "out"
            elif norm < self.config.direction_px:
                move = recent[-1].direction
        held = (
            move == "unknown"
            and bool(history)
            and history[-1].arm == arm
            and np.linalg.norm(xy - history[-1].xy) < self.config.hold_px
        )
        if held:
            move = history[-1].direction
        if move == "unknown":
            return Binding(arm, move, "unresolved")
        road = self.config.roads[arm]
        observed = road.inbound if move == "in" else road.outbound
        if held:
            matched = [b for b in matched if b.region == observed]
        lane = (
            matched[0].key
            if len(matched) == 1 and matched[0].region == observed
            else "unresolved"
        )
        correction = (
            (spatial, observed)
            if road.audit_direction and spatial and spatial != observed
            else None
        )
        return Binding(arm, move, lane, correction)
