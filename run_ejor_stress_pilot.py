"""Calibrated stress-test pilot for EJOR: tighter capacity (P=6.5) + severe shocks (150 runs)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from sim_control import LinkFailure, NodeOutage, SupplyShock, run_ejor_trial


SCENARIOS = (
    "Baseline_Tight",
    "Famine_Pulse_4d",
    "Tech_Disruption",
    "Link_Failure_75",
    "Node_Outage_40",
)

ARCHITECTURES = (
    "decentralized_reactive",
    "decentralized_adaptive",
    "decentralized_feedback",
    "centralized_benchmark",
)


def _make_disturbances(scenario: str, seed: int) -> Tuple[List[Any], int | None]:
    t_shock = 240  # Day 10
    if scenario == "Baseline_Tight":
        return [], None
    if scenario == "Famine_Pulse_4d":
        return [SupplyShock(start_step=t_shock, end_step=t_shock + 96, item_ids=[0, 1], factor=0.25)], t_shock
    if scenario == "Tech_Disruption":
        return [SupplyShock(start_step=t_shock, end_step=None, item_ids=[2], factor=3.0)], t_shock
    if scenario == "Link_Failure_75":
        return [LinkFailure(trigger_step=t_shock, drop_fraction=0.75, rng_seed=seed)], t_shock
    if scenario == "Node_Outage_40":
        return [NodeOutage(trigger_step=t_shock, fraction=0.40, rng_seed=seed, kill_nodes=False)], t_shock
    raise ValueError(scenario)


def _run_one(task: Tuple[str, str, int]) -> Dict[str, Any]:
    scenario, arch, seed = task
    dists, shock_step = _make_disturbances(scenario, seed)
    res = run_ejor_trial(
        architecture=arch,
        seed=seed,
        num_agents=30,
        num_days=40,
        network_param_k=4,
        production_qty=6.5,
        disturbances=dists,
        shock_step=shock_step,
    )
    res["scenario"] = scenario
    return res


def main() -> None:
    out_dir = Path("outputs/ejor_study")
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(100, 110))
    tasks = [(sc, arch, s) for sc in SCENARIOS for arch in ARCHITECTURES for s in seeds]
    print(f"Running EJOR calibrated stress pilot ({len(tasks)} simulations, P=6.5)...", flush=True)

    results: List[Dict[str, Any]] = []
    max_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: (SCENARIOS.index(r["scenario"]), ARCHITECTURES.index(r["architecture"]), r["seed"]))

    fieldnames = [
        "scenario", "architecture", "seed", "num_agents", "num_days",
        "survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv",
        "final_consensus_cv", "mean_viability_margin", "recovery_time_hours",
        "total_comm_messages",
    ]
    raw_path = out_dir / "stress_pilot_raw.csv"
    with open(raw_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"\nSaved {raw_path}\n")
    for sc in SCENARIOS:
        print(f"=== {sc} ===")
        for arch in ARCHITECTURES:
            sub = [r for r in results if r["scenario"] == sc and r["architecture"] == arch]
            surv = [r["survival_final_pct"] for r in sub]
            tr = [r["mean_trades_per_hour"] for r in sub]
            cv = [r["mean_consensus_cv"] for r in sub if not np.isnan(r["mean_consensus_cv"])]
            vm = [r["mean_viability_margin"] for r in sub]
            rec = [r["recovery_time_hours"] for r in sub if not np.isnan(r["recovery_time_hours"])]
            msgs = np.mean([r["total_comm_messages"] for r in sub])
            rec_str = f"{np.mean(rec):.1f}h (n={len(rec)})" if rec else "N/A"
            print(
                f"  {arch:24s} | Surv={np.mean(surv):5.1f}+-{np.std(surv, ddof=1):4.1f}% "
                f"| Trades/h={np.mean(tr):4.1f} | CV={np.mean(cv):.3f} "
                f"| Viab={np.mean(vm):.3f} | Rec={rec_str:14s} | Msgs={msgs:8.0f}"
            )


if __name__ == "__main__":
    main()
