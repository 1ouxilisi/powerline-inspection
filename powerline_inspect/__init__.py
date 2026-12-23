"""电力线路无人机巡检 · 走廊外部隐患风险判定 MVP."""

__version__ = "0.1.0"

from .rules import (  # noqa: F401
    CLASS_WEIGHTS,
    LEVEL_ORDER,
    evaluate_detections,
    load_corridor,
    risk_level,
)