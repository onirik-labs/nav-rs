"""What the session needs to know about a robot, and what it asks of one.

`RobotSpec` is plain data: the footprint and limits handed to nav_rs, the odometry geometry, the
scan height, the camera, the chase-camera distances. A `Robot` adapter builds its MJCF and runs its
low-level law inside each physics step; it never decides where to go.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass
class RobotSpec:
    name: str
    footprint: dict[str, float]
    limits: dict[str, float]
    wheel_radius: float
    track: float
    ticks_per_rev: int = 4096
    odometry: str = "diff_drive"  # or "distance_gyro": distance from the wheels, yaw from the gyro
    scan_height: float = 0.18
    camera: str = "eye_camera"
    camera_fovy: float = 80.0
    controller: str = "rpp"
    has_pan: bool = False
    chase_back_m: float = 2.2
    chase_up_m: float = 1.3
    slip_scales: tuple[float, float] = (1.25, 1.0)
    base_body: str = "base"
    extra: dict[str, Any] = field(default_factory=dict)


class Robot(Protocol):
    """A robot adapter. `model`/`data` are MuJoCo's; `cmd` is the admitted twist."""

    spec: RobotSpec

    def build_xml(self, world_xml: Optional[str], cache: Any) -> str: ...

    def bind(self, model: Any, data: Any) -> None: ...

    def settle(self, model: Any, data: Any) -> None: ...

    def low_level(self, model: Any, data: Any, cmd: tuple[float, float], dt: float) -> None: ...

    def wheel_angles(self, model: Any, data: Any) -> tuple[float, float]: ...

    def gyro_z(self, model: Any, data: Any) -> float: ...

    def health(self, model: Any, data: Any) -> Optional[str]: ...

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]: ...
