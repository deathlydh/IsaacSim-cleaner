"""CleanerHAL shared protocol and adapters package."""
from adapters.base import (
    CapturedFrame,
    CleanerHAL,
    CleanerTelemetry,
    CleaningMode,
    ModuleStatus,
    NavigationResult,
    ResourceState,
    RobotPose,
    ServiceActionResult,
)

__all__ = [
    "CapturedFrame",
    "CleanerHAL",
    "CleanerTelemetry",
    "CleaningMode",
    "ModuleStatus",
    "NavigationResult",
    "ResourceState",
    "RobotPose",
    "ServiceActionResult",
]
