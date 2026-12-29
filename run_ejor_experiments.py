"""Full EJOR benchmark campaign: 5 architectures x 5 scenarios x 30 matched seeds (750 runs)
plus scalability sweep N in {30, 60, 120, 200} x 3 architectures x 10 seeds (120 runs).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
import time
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
    "undamped_feedback",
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


def _run_main_one(task: Tuple[str, str, int]) -> Dict[str, Any]:
    scenario, arch, seed = task
    t0 = time.perf_counter()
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
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def _run_scale_one(task: Tuple[int, str, int]) -> Dict[str, Any]:
    n_ag, arch, seed = task
    t0 = time.perf_counter()
    res = run_ejor_trial(
        architecture=arch,
        seed=seed,
        num_agents=n_ag,
        num_days=40,
        network_param_k=4,
        production_qty=6.5,
        disturbances=[],
        shock_step=None,
    )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def main() -> None:
    out_dir = Path("outputs/ejor_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    # --- Part A: Main 30-seed benchmark (750 runs) ---
    seeds_main = list(range(100, 130))
    tasks_main = [(sc, arch, s) for sc in SCENARIOS for arch in ARCHITECTURES for s in seeds_main]
    print(f"Running EJOR main benchmark ({len(tasks_main)} runs on {max_workers} workers)...", flush=True)

    main_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_main_one, t) for t in tasks_main]
        for f in as_completed(futs):
            main_res.append(f.result())

    main_res.sort(key=lambda r: (SCENARIOS.index(r["scenario"]), ARCHITECTURES.index(r["architecture"]), r["seed"]))
    fields_main = [
        "scenario", "architecture", "seed", "num_agents", "num_days",
        "survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv",
        "final_consensus_cv", "mean_viability_margin", "recovery_time_hours",
        "total_comm_messages", "elapsed_s",
    ]
    with open(out_dir / "ejor_main_raw.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields_main)
        w.writeheader()
        for r in main_res:
            w.writerow({k: r.get(k, "") for k in fields_main})

    print("\n=== EJOR MAIN BENCHMARK (30 seeds) ===")
    for sc in SCENARIOS:
        print(f"\n[{sc}]")
        for arch in ARCHITECTURES:
            sub = [r for r in main_res if r["scenario"] == sc and r["architecture"] == arch]
            surv = [r["survival_final_pct"] for r in sub]
            tr = [r["mean_trades_per_hour"] for r in sub]
            cv = [r["mean_consensus_cv"] for r in sub if not np.isnan(r["mean_consensus_cv"])]
            vm = [r["mean_viability_margin"] for r in sub]
            msgs = np.mean([r["total_comm_messages"] for r in sub])
            print(
                f"  {arch:24s} | Surv={np.mean(surv):5.1f}+-{np.std(surv, ddof=1):4.1f}% "
                f"| Tr/h={np.mean(tr):4.2f} | CV={np.mean(cv):.3f} | Viab={np.mean(vm):.3f} | Msgs={msgs:8.0f}"
            )

    # --- Part B: Scalability sweep (N in {30, 60, 120, 200}, 10 seeds, 3 architectures = 120 runs) ---
    scale_archs = ("decentralized_reactive", "decentralized_feedback", "centralized_benchmark")
    scale_ns = (30, 60, 120, 200)
    seeds_scale = list(range(200, 210))
    tasks_scale = [(n_ag, arch, s) for n_ag in scale_ns for arch in scale_archs for s in seeds_scale]
    print(f"\nRunning EJOR scalability sweep ({len(tasks_scale)} runs)...", flush=True)

    scale_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_scale_one, t) for t in tasks_scale]
        for f in as_completed(futs):
            scale_res.append(f.result())

    scale_res.sort(key=lambda r: (r["num_agents"], scale_archs.index(r["architecture"]), r["seed"]))
    fields_scale = [
        "num_agents", "architecture", "seed", "survival_final_pct",
        "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin",
        "total_comm_messages", "elapsed_s",
    ]
    with open(out_dir / "ejor_scalability_raw.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields_scale)
        w.writeheader()
        for r in scale_res:
            w.writerow({k: r.get(k, "") for k in fields_scale})

    print("\n=== EJOR SCALABILITY (10 seeds) ===")
    for n_ag in scale_ns:
        print(f"\n[N={n_ag}]")
        for arch in scale_archs:
            sub = [r for r in scale_res if r["num_agents"] == n_ag and r["architecture"] == arch]
            surv = [r["survival_final_pct"] for r in sub]
            cv = [r["mean_consensus_cv"] for r in sub if not np.isnan(r["mean_consensus_cv"])]
            msgs = np.mean([r["total_comm_messages"] for r in sub])
            elap = np.mean([r["elapsed_s"] for r in sub])
            print(
                f"  {arch:24s} | Surv={np.mean(surv):5.1f}+-{np.std(surv, ddof=1):4.1f}% "
                f"| CV={np.mean(cv):.3f} | Msgs={msgs:10.0f} | Time={elap:5.2f}s"
            )


if __name__ == "__main__":
    main()
