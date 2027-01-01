"""Standalone reproducible order-sensitivity sweep (10 seeds x 3 orderings under Famine_Pulse_4d)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_control.controllers import build_ejor_scenario
from sim_control.disturbances import DisturbanceSchedule, SupplyShock
from sim_control.feedback_controller import DistributedFeedbackController
from sim_control.metrics import ControlStepTracker, compute_resilience_metrics
from sim_econ.engine import SimulationEngine

OUT_DIR = ROOT / "outputs" / "ejor_study"
SEEDS = list(range(100, 110))


def _run_order(order_mode: str, seed: int) -> Dict[str, Any]:
    cfg = build_ejor_scenario("decentralized_feedback", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    sched = DisturbanceSchedule([SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)])
    ctrl = DistributedFeedbackController(target_degree=4)
    ord_rng = np.random.default_rng(1000 + seed)

    n_ag = len(cfg.agents)

    def _hook(s: int, e: Any) -> None:
        sched(s, e)
        if order_mode == "forward":
            order = list(range(n_ag))
        elif order_mode == "reverse":
            order = list(range(n_ag - 1, -1, -1))
        elif order_mode == "random_per_step":
            order = [int(x) for x in ord_rng.permutation(n_ag)]
        else:
            raise ValueError(order_mode)
        ctrl(s, e, agent_order=order)
        sched(s, e)

    hist = eng.run(step_hook=_hook, post_step_hook=tr)
    m = compute_resilience_metrics(hist, tr, shock_step=240)
    return {
        "order_mode": order_mode,
        "seed": seed,
        "survival_final_pct": round(float(m["survival_final_pct"]), 4),
        "mean_consensus_cv": round(float(m["mean_consensus_cv"]), 6),
        "switches": int(ctrl.switch_count),
    }


def main() -> None:
    rows: List[Dict[str, Any]] = []
    for mode in ("forward", "reverse", "random_per_step"):
        mode_rows = [_run_order(mode, s) for s in SEEDS]
        rows.extend(mode_rows)
        surv = np.array([r["survival_final_pct"] for r in mode_rows])
        cv = np.array([r["mean_consensus_cv"] for r in mode_rows])
        sw = np.array([r["switches"] for r in mode_rows])
        print(
            f"{mode:15s}: surv={np.mean(surv):.1f} +- {np.std(surv, ddof=1):.1f}%, "
            f"CV={np.mean(cv):.3f}, switches={np.mean(sw):.1f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "ejor_order_sensitivity.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["order_mode", "seed", "survival_final_pct", "mean_consensus_cv", "switches"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
