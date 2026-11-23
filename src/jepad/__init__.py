"""jepad — Proprioceptive JEPA Sidecar Daemon & Hardware Bring-Up Tools for Microduck / Phoebe."""
from __future__ import annotations

__version__ = "0.2.6"

from .daemon import (  # noqa: F401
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
    OnnxFastJepaPlanner,
    OnnxJepaEngine,
    ParsedRobotState,
    build_obs_61_from_robot_state,
)
