"""Generate EJOR dynamic trajectories (Famine_Pulse_4d, 10 seeds) and controller gain sensitivity (90 runs)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from sim_control import (
    ControlStepTracker,
    DisturbanceSchedule,
    DistributedFeedbackController,
    SupplyShock,
    build_ejor_scenario,
    compute_resilience_metrics,
)
from sim_econ.engine import SimulationEngine


def _run_traj_one(task: Tuple[str, int]) -> Tuple[str, int, np.ndarray, np.ndarray]:
    arch, seed = task
    cfg = build_ejor_scenario(arch, seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    hooks: List[Any] = [DisturbanceSchedule([SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)])]
    if arch == "decentralized_feedback":
        hooks.append(DistributedFeedbackController(target_degree=4))
    elif arch == "undamped_feedback":
        hooks.append(
            DistributedFeedbackController(
                target_degree=4, urgency_trigger=0.25, self_urgency_max=0.15,
                min_local_surplus=3.0, max_target_stock=2.0, cooldown_hours=12,
                switch_prob=1.0, anti_herding=False, same_type_only=True,
            )
        )
    hist = eng.run(step_hook=lambda s, e: [h(s, e) for h in hooks], post_step_hook=tr)
    surv_t = 100.0 * hist.alive_count / 30.0
    cv_t = tr.price_consensus_cv
    return arch, seed, surv_t, cv_t


def _run_sens_one(task: Tuple[str, float, int, float, int]) -> Dict[str, Any]:
    label, p_sw, t_cool, th_urg, seed = task
    cfg = build_ejor_scenario("decentralized_feedback", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    sched = DisturbanceSchedule([SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)])
    ctrl = DistributedFeedbackController(
        target_degree=4, urgency_trigger=th_urg, cooldown_hours=t_cool, switch_prob=p_sw,
        anti_herding=True, same_type_only=True,
    )
    hist = eng.run(step_hook=lambda s, e: (sched(s, e), ctrl(s, e)), post_step_hook=tr)
    m = compute_resilience_metrics(hist, tr, shock_step=240)
    m.update({"config": label, "p_sw": p_sw, "t_cool": t_cool, "th_urg": th_urg, "seed": seed, "switches": ctrl.switch_count})
    return m


def main() -> None:
    out_dir = Path("outputs/ejor_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    # 1. Dynamic trajectories (4 archs x 10 seeds = 40 runs)
    traj_archs = ("decentralized_reactive", "undamped_feedback", "decentralized_feedback", "centralized_benchmark")
    seeds = list(range(100, 110))
    tasks_t = [(a, s) for a in traj_archs for s in seeds]
    print(f"Running EJOR trajectory sweep ({len(tasks_t)} runs)...", flush=True)

    by_arch_surv: Dict[str, List[np.ndarray]] = {a: [] for a in traj_archs}
    by_arch_cv: Dict[str, List[np.ndarray]] = {a: [] for a in traj_archs}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_run_traj_one, t) for t in tasks_t]):
            arch, _seed, surv_t, cv_t = f.result()
            by_arch_surv[arch].append(surv_t)
            by_arch_cv[arch].append(cv_t)

    with open(out_dir / "ejor_famine_trajectories.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "architecture", "surv_mean", "cv_mean"])
        for arch in traj_archs:
            sm = np.mean(np.vstack(by_arch_surv[arch]), axis=0)
            cm = np.nanmean(np.vstack(by_arch_cv[arch]), axis=0)
            for t in range(len(sm)):
                w.writerow([t, arch, round(float(sm[t]), 3), round(float(cm[t]), 5) if np.isfinite(cm[t]) else ""])
    print("Saved ejor_famine_trajectories.csv", flush=True)

    # 2. Controller parameter sensitivity on Famine_Pulse_4d (9 configs x 10 seeds = 90 runs)
    configs = [
        ("Baseline (p=0.35, cool=24h, th=0.40)", 0.35, 24, 0.40),
        ("Low Prob (p=0.15)", 0.15, 24, 0.40),
        ("High Prob (p=0.65)", 0.65, 24, 0.40),
        ("Always Switch (p=1.00)", 1.00, 24, 0.40),
        ("Fast Cooldown (6h)", 0.35, 6, 0.40),
        ("Medium Cooldown (12h)", 0.35, 12, 0.40),
        ("Slow Cooldown (48h)", 0.35, 48, 0.40),
        ("Sensitive Trigger (th=0.25)", 0.35, 24, 0.25),
        ("Conservative Trigger (th=0.60)", 0.35, 24, 0.60),
    ]
    tasks_s = [(lbl, p, c, th, s) for (lbl, p, c, th) in configs for s in seeds]
    print(f"Running controller sensitivity ({len(tasks_s)} runs)...", flush=True)

    s_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_run_sens_one, t) for t in tasks_s]):
            s_res.append(f.result())

    with open(out_dir / "ejor_controller_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["config", "p_sw", "t_cool", "th_urg", "seed", "survival_final_pct", "mean_consensus_cv", "mean_trades_per_hour", "switches"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in s_res:
            w.writerow({k: r.get(k, "") for k in fields})

    print("\n=== CONTROLLER SENSITIVITY (Famine_Pulse_4d, 10 seeds) ===")
    for lbl, _p, _c, _th in configs:
        sub = [r for r in s_res if r["config"] == lbl]
        surv = [r["survival_final_pct"] for r in sub]
        cv = [r["mean_consensus_cv"] for r in sub if np.isfinite(r["mean_consensus_cv"])]
        sw = [r["switches"] for r in sub]
        print(f"  {lbl:34s} | Surv={np.mean(surv):5.1f}+-{np.std(surv,ddof=1):4.1f}% | CV={np.mean(cv):.3f} | Switches={np.mean(sw):5.1f}")


if __name__ == "__main__":
    main()
