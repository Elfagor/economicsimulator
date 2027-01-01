"""Control architectures for EJOR multi-agent network experiments."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

from sim_econ.engine import SimulationEngine
from sim_econ.models import ItemSpec, ItemType
from sim_econ.presets import build_parametric_scenario

from .disturbances import DisturbanceSchedule
from .feedback_controller import CentralizedSparseController, DistributedFeedbackController
from .metrics import ControlStepTracker, compute_resilience_metrics

VALID_ARCHITECTURES = (
    "decentralized_reactive",
    "decentralized_adaptive",
    "undamped_feedback",
    "decentralized_feedback",
    "centralized_sparse",
    "centralized_benchmark",
)


def build_ejor_scenario(
    architecture: str,
    seed: int = 100,
    num_agents: int = 30,
    num_days: int = 40,
    network_param_k: int = 4,
    production_qty: float = 10.0,
    network_topology: str = "watts_strogatz",
    network_param_p: Optional[float] = None,
) -> Any:
    """Build a baseline SimulationConfig for one of the three EJOR control architectures."""
    if architecture not in VALID_ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{architecture}'; expected one of {VALID_ARCHITECTURES}")

    items = [
        ItemSpec(0, "Cibo_3g", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(1, "Grano_15g", ItemType.GOOD, shelf_life_days=15.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Metallo_Inf", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(3, "Trasporto_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(4, "Cura_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
    ]

    is_central = architecture == "centralized_benchmark"
    is_reconv = architecture in ("decentralized_adaptive", "centralized_benchmark")
    is_altruism = True  # Harmonized mutual-aid baseline across all architectures

    p_val = 0.0 if (network_topology == "erdos_renyi" and network_param_p is None) else (0.25 if network_param_p is None else float(network_param_p))

    cfg = build_parametric_scenario(
        num_agents=num_agents,
        num_goods=3,
        num_services=2,
        production_qty=production_qty,
        requirement_qty=1.0,
        deprivation_hours_z=72.0,
        num_days=num_days,
        central_market=is_central,
        network_topology=network_topology,
        network_param_k=network_param_k,
        network_param_p=p_val,
        neighbors_contacted_per_hour=4,
        hoarder_share=0.20,
        intermediary_share=0.0,
        enable_reconversion=is_reconv,
        enable_learning=False,
        record_agent_item_tensors=False,
        seed=seed,
    )
    cfg.items = items
    cfg.resell_goods_by_anyone = True
    cfg.enable_service_eod_discount = True
    cfg.enable_commodity_money = True
    cfg.enable_altruism = is_altruism
    cfg.name = f"ejor_{architecture}_N{num_agents}_s{seed}"
    return cfg


def run_ejor_trial(
    architecture: str,
    seed: int = 100,
    num_agents: int = 30,
    num_days: int = 40,
    network_param_k: int = 4,
    production_qty: float = 10.0,
    disturbances: Optional[Sequence[Any]] = None,
    shock_step: Optional[int] = None,
    network_topology: str = "watts_strogatz",
    network_param_p: Optional[float] = None,
    controller_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one controlled trial with optional exogenous disturbances and return metrics."""
    cfg = build_ejor_scenario(
        architecture=architecture,
        seed=seed,
        num_agents=num_agents,
        num_days=num_days,
        network_param_k=network_param_k,
        production_qty=production_qty,
        network_topology=network_topology,
        network_param_p=network_param_p,
    )
    engine = SimulationEngine(cfg)
    tracker = ControlStepTracker(cfg.total_steps)
    dist_sched = DisturbanceSchedule(disturbances) if disturbances else None
    ctrl_hook: Any = None
    if architecture == "decentralized_feedback":
        kw = dict(controller_kwargs or {})
        kw.setdefault("target_degree", network_param_k)
        ctrl_hook = DistributedFeedbackController(**kw)
    elif architecture == "centralized_sparse":
        ctrl_hook = CentralizedSparseController()
    elif architecture == "undamped_feedback":
        ctrl_hook = DistributedFeedbackController(
            target_degree=network_param_k,
            urgency_trigger=0.25,
            self_urgency_max=0.15,
            min_local_surplus=3.0,
            max_target_stock=2.0,
            cooldown_hours=12,
            switch_prob=1.0,
            anti_herding=False,
        )

    def _combined_hook(step: int, eng: Any) -> None:
        if dist_sched is not None:
            dist_sched(step, eng)
        if ctrl_hook is not None:
            ctrl_hook(step, eng)
            if dist_sched is not None:
                # Re-align SupplyShock multipliers with any same-step controller switches before production
                dist_sched(step, eng)

    has_hooks = (dist_sched is not None) or (ctrl_hook is not None)
    history = engine.run(step_hook=_combined_hook if has_hooks else None, post_step_hook=tracker)
    metrics = compute_resilience_metrics(history, tracker, shock_step=shock_step)
    metrics.update({
        "architecture": architecture,
        "seed": seed,
        "num_agents": num_agents,
        "num_days": num_days,
    })
    return metrics
