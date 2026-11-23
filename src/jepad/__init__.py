"""jepad — Proprioceptive JEPA Sidecar Daemon & Hardware Bring-Up Tools for Microduck-Class Robots."""
from __future__ import annotations

__version__ = "0.2.6"

from .daemon import (
    API_VERSION,
    DEFAULT_SOCK,
    HIST_LEN,
    HOME_POS,
    IIR_ALPHA,
    MOUTH_INDEX,
    OBS_DIM,
    SERVOS,
    JepaTick,
    ObsParserState,
    OnnxJepaEngine,
    ParsedRobotState,
    build_obs_61_from_robot_state,
    check_robotd_config,
)

__all__ = [
    "API_VERSION",
    "DEFAULT_SOCK",
    "HIST_LEN",
    "HOME_POS",
    "IIR_ALPHA",
    "MOUTH_INDEX",
    "OBS_DIM",
    "SERVOS",
    "JepaTick",
    "ObsParserState",
    "OnnxJepaEngine",
    "ParsedRobotState",
    "__version__",
    "build_obs_61_from_robot_state",
    "check_robotd_config",
]
