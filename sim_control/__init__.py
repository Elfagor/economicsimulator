"""Engineering control, disturbance injection, and resilience metrics for EJOR studies.

This package wraps ``sim_econ.SimulationEngine`` without altering the core
economic simulator defaults.
"""

from .controllers import build_ejor_scenario, run_ejor_trial
from .disturbances import (
    DisturbanceSchedule,
    LinkFailure,
    NodeOutage,
    SupplyShock,
)
from .feedback_controller import DistributedFeedbackController
from .metrics import ControlStepTracker, compute_resilience_metrics

__all__ = [
    "ControlStepTracker",
    "DistributedFeedbackController",
    "DisturbanceSchedule",
    "LinkFailure",
    "NodeOutage",
    "SupplyShock",
    "build_ejor_scenario",
    "compute_resilience_metrics",
    "run_ejor_trial",
]
