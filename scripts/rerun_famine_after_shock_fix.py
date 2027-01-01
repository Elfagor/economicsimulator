"""Re-run affected Famine_Pulse_4d campaigns after fixing SupplyShock restoration bug."""

from __future__ import annotations

import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_control.controllers import build_ejor_scenario, run_ejor_trial
from sim_control.disturbances import DisturbanceSchedule, SupplyShock
from sim_control.feedback_controller import DistributedFeedbackController
from sim_control.metrics import ControlStepTracker, compute_resilience_metrics
from sim_econ.engine import SimulationEngine

OUT_DIR = ROOT / "outputs" / "ejor_study"
FAMINE = lambda: [SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)]
TECH = lambda: [SupplyShock(start_step=240, item_ids=[2], factor=3.0)]


def _run_main_job(t: Tuple[str, str, int]) -> Tuple[str, str, int, Dict[str, Any]]:
    scen, arch, seed = t
    dist = FAMINE() if scen == "Famine_Pulse_4d" else TECH()
    t0 = time.perf_counter()
    res = run_ejor_trial(arch, seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5, disturbances=dist, shock_step=240)
    res["elapsed_s"] = time.perf_counter() - t0
    return scen, arch, seed, res


def _run_rev_job(t: Tuple[int, str, int, str, Any]) -> Tuple[int, Dict[str, Any]]:
    idx, arch, seed, topo, kw = t
    return idx, run_ejor_trial(arch, seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5, disturbances=FAMINE(), shock_step=240, network_topology=topo, controller_kwargs=kw)


def _run_traj_job(t: Tuple[str, int]) -> Tuple[str, np.ndarray, np.ndarray]:
    arch, seed = t
    cfg = build_ejor_scenario(arch, seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    sched = DisturbanceSchedule(FAMINE())
    ctrl = None
    if arch == "decentralized_feedback":
        ctrl = DistributedFeedbackController(target_degree=4)
    elif arch == "undamped_feedback":
        ctrl = DistributedFeedbackController(target_degree=4, urgency_trigger=0.25, self_urgency_max=0.15, min_local_surplus=3.0, max_target_stock=2.0, cooldown_hours=12, switch_prob=1.0, anti_herding=False, same_type_only=True)

    def _hook(s: int, e: Any) -> None:
        sched(s, e)
        if ctrl is not None:
            ctrl(s, e)
            sched(s, e)

    hist = eng.run(step_hook=_hook, post_step_hook=tr)
    return arch, 100.0 * hist.alive_count / 30.0, tr.price_consensus_cv


def _run_sens_job(t: Tuple[str, float, int, float, int]) -> Dict[str, Any]:
    lbl, p_sw, cool, th, seed = t
    cfg = build_ejor_scenario("decentralized_feedback", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    sched = DisturbanceSchedule(FAMINE())
    fb = DistributedFeedbackController(target_degree=4, urgency_trigger=th, cooldown_hours=cool, switch_prob=p_sw)

    def _hook(s: int, e: Any) -> None:
        sched(s, e)
        fb(s, e)
        sched(s, e)

    hist = eng.run(step_hook=_hook, post_step_hook=tr)
    m = compute_resilience_metrics(hist, tr, shock_step=240)
    return {"config": lbl, "p_sw": p_sw, "t_cool": cool, "th_urg": th, "seed": seed, "survival_final_pct": m["survival_final_pct"], "mean_consensus_cv": m["mean_consensus_cv"], "mean_trades_per_hour": m["mean_trades_per_hour"], "switches": fb.switch_count}


def main() -> None:
    # 1. Main Famine & Tech_Disruption (5 archs x 30 seeds x 2 scenarios = 300 runs)
    print("1/4 Running 300 main Famine + Tech_Disruption runs...", flush=True)
    main_archs = ("decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "decentralized_feedback", "centralized_benchmark")
    main_scens = ("Famine_Pulse_4d", "Tech_Disruption")
    main_res: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for sc, ar, sd, res in ex.map(_run_main_job, [(sc, a, s) for sc in main_scens for a in main_archs for s in range(100, 130)]):
            main_res[(sc, ar, sd)] = res

    m_csv = OUT_DIR / "ejor_main_raw.csv"
    m_rows = [r for r in csv.DictReader(open(m_csv, encoding="utf-8")) if r["scenario"] in main_scens and r["architecture"] in main_archs]
    m_fields = list(m_rows[0].keys())
    if "recovery_status" not in m_fields:
        m_fields.append("recovery_status")
    for r in m_rows:
        res = main_res[(r["scenario"], r["architecture"], int(r["seed"]))]
        for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "final_consensus_cv", "mean_viability_margin", "recovery_time_hours", "total_comm_messages", "elapsed_s"):
            if k in r:
                v = res[k]
                r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
        if "recovery_status" in res:
            r["recovery_status"] = str(res["recovery_status"])
    raw_corr_dir = OUT_DIR / "raw_corrected"
    raw_corr_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_corr_dir / "ejor_main_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m_fields); w.writeheader(); w.writerows(m_rows)

    # 2. Revision Famine (Ablation 3,4,5,6 + SparseCentral Famine + ER_Damped_FB Famine)
    print("2/4 Running 180 revision Famine runs...", flush=True)
    rv_csv = OUT_DIR / "ejor_revision_raw.csv"
    rv_all = list(csv.DictReader(open(rv_csv, encoding="utf-8")))
    rv_fields = list(rv_all[0].keys())
    kw_map = {
        "3_Reconfig_Raw": {"enable_healing": False, "enable_reconfig": True, "anti_herding": False, "switch_prob": 1.0, "cooldown_hours": 0},
        "4_Reconfig_AntiHerd": {"enable_healing": False, "enable_reconfig": True, "anti_herding": True, "switch_prob": 1.0, "cooldown_hours": 0},
        "5_Reconfig_Damped": {"enable_healing": False, "enable_reconfig": True, "anti_herding": True, "switch_prob": 0.35, "cooldown_hours": 24},
        "6_Full_Damped_FB": {"enable_healing": True, "enable_reconfig": True, "anti_herding": True, "switch_prob": 0.35, "cooldown_hours": 24},
    }
    rev_arms = ("3_Reconfig_Raw", "4_Reconfig_AntiHerd", "5_Reconfig_Damped", "6_Full_Damped_FB", "Centralized_Sparse", "ER_Damped_FB")
    rv_rows = [r for r in rv_all if r["scenario"] == "famine" and r["arm"] in rev_arms]
    rev_tasks = [(i, r["architecture"], int(r["seed"]), r["network_topology"], kw_map.get(r["arm"])) for i, r in enumerate(rv_rows)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, res in ex.map(_run_rev_job, rev_tasks):
            for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                v = res[k]
                rv_rows[i][k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
    with open(raw_corr_dir / "ejor_revision_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rv_fields); w.writeheader(); w.writerows(rv_rows)

    # 3. Trajectories (3 archs x 10 seeds = 30 runs -> 2880 rows)
    print("3/4 Running 30 trajectory Famine runs...", flush=True)
    traj_archs = ("undamped_feedback", "decentralized_feedback", "centralized_benchmark")
    by_s: Dict[str, List[np.ndarray]] = {a: [] for a in traj_archs}
    by_c: Dict[str, List[np.ndarray]] = {a: [] for a in traj_archs}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for ar, st, ct in ex.map(_run_traj_job, [(a, s) for a in traj_archs for s in range(100, 110)]):
            by_s[ar].append(st); by_c[ar].append(ct)
    tr_csv = OUT_DIR / "ejor_famine_trajectories.csv"
    tr_rows = [r for r in csv.DictReader(open(tr_csv, encoding="utf-8")) if r["architecture"] in traj_archs]
    sm_map = {a: np.mean(np.vstack(by_s[a]), axis=0) for a in traj_archs}
    cm_map = {a: np.nanmean(np.vstack(by_c[a]), axis=0) for a in traj_archs}
    for r in tr_rows:
        ar = r["architecture"]
        t = int(r["step"])
        r["surv_mean"] = str(round(float(sm_map[ar][t]), 3))
        r["cv_mean"] = str(round(float(cm_map[ar][t]), 5)) if np.isfinite(cm_map[ar][t]) else ""
    with open(raw_corr_dir / "ejor_famine_trajectories.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "architecture", "surv_mean", "cv_mean"]); w.writeheader(); w.writerows(tr_rows)

    # 4. Sensitivity (9 configs x 10 seeds = 90 runs)
    print("4/4 Running 90 sensitivity Famine runs...", flush=True)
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
    with ProcessPoolExecutor(max_workers=10) as ex:
        s_res = list(ex.map(_run_sens_job, [(lbl, p, c, th, s) for (lbl, p, c, th) in configs for s in range(100, 110)]))
    with open(raw_corr_dir / "ejor_controller_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "p_sw", "t_cool", "th_urg", "seed", "survival_final_pct", "mean_consensus_cv", "mean_trades_per_hour", "switches"])
        w.writeheader(); w.writerows(s_res)

    print("All Famine + Tech_Disruption re-runs saved to raw_corrected/! Assembling final dataset...", flush=True)
    import scripts.assemble_ejor_dataset as aed
    aed.main(require_corrected=True)


if __name__ == "__main__":
    main()
