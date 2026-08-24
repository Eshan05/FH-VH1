"""Compatibility entry point for existing L3 replay commands."""

from video_intelligence.l3 import main, render
from video_intelligence.analysis.movements import (
    MOTOR_VEHICLE_CLASSES,
    Movement,
    build_movements,
    classify_arm,
)

__all__ = [
    "MOTOR_VEHICLE_CLASSES",
    "Movement",
    "build_movements",
    "classify_arm",
    "main",
    "render",
]


def __getattr__(name):
    if name == "ARM_NAMES":
        from video_intelligence.shared.level_config import L3Config

        return L3Config.load().names
    raise AttributeError(name)


if __name__ == "__main__":
    main()
