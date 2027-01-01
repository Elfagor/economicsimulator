"""Recompute CV (excluding |V(t)| < 2 steps) for collapsed runs in ejor_main_raw.csv,
recompute Table 4/5 statistics, and collect switching/healing diagnostics for Damped FB.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_control.controllers import build_ejor_scenario, run_ejor_trial
from sim_control.disturbances import DisturbanceSchedule, LinkFailure, NodeOutage, SupplyShock
from sim_control.feedback_controller import DistributedFeedbackController
from sim_control.metrics import ControlStepTracker, compute_resilience_metrics
from sim_econ.engine import SimulationEngine

MAIN_CSV = ROOT / "outputs" / "ejor_study" / "ejor_main_raw.csv"
SUM_CSV = ROOT / "outputs" / "ejor_study" / "ejor_main_summary.csv"
OUT_TXT = ROOT / "outputs" / "ejor_study" / "ejor_v4_stats.txt"


def _dist(scen: str) -> Tuple[List[Any], int | None]:
    if scen == "Baseline_Tight":
        return [], None
    if scen == "Famine_Pulse_4d":
        return [SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)], 240
    if scen == "Tech_Disruption":
        return [SupplyShock(start_step=240, end_step=960, item_ids=[2], factor=3.0)], 240
    if scen == "Link_Failure_75":
        return [LinkFailure(trigger_step=240, drop_fraction=0.75, rng_seed=999)], 240
    if scen == "Node_Outage_40":
        return [NodeOutage(trigger_step=240, fraction=0.40, rng_seed=999)], 240
    raise ValueError(scen)


def _rerun_cv(task: Tuple[str, str, int]) -> Tuple[str, str, int, float, float, float]:
    scen, arch, seed = task
    dist, shock_step = _dist(scen)
    res = run_ejor_trial(
        architecture=arch,
        seed=seed,
        num_agents=30,
        num_days=40,
        network_param_k=4,
        production_qty=6.5,
        disturbances=dist,
        shock_step=shock_step,
    )
    # Also compute valid CV fraction by checking alive_count >= 2? Here return updated mean/final CV
    return scen, arch, seed, res["mean_consensus_cv"], res["final_consensus_cv"], res["survival_final_pct"]


def _diag_fb(task: Tuple[str, int]) -> Tuple[str, int, int, int, int]:
    scen, seed = task
    dist, shock_step = _dist(scen)
    cfg = build_ejor_scenario("decentralized_feedback", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    engine = SimulationEngine(cfg)
    fb = DistributedFeedbackController(target_degree=4)
    sched = DisturbanceSchedule(dist) if dist else None

    def _hook(step: int, eng: Any) -> None:
        if sched is not None:
            sched(step, eng)
        fb(step, eng)

    engine.run(step_hook=_hook)
    return scen, seed, fb.switch_count, fb.heal_count, len(fb._last_switch_step)


def _w_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    d = x - y
    valid = ~np.isnan(d)
    d = d[valid]
    if len(d) == 0:
        return float("nan"), float("nan"), 1.0, 0.0
    m = float(np.mean(d))
    ci = float(1.96 * np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    nz = d[np.abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return m, ci, 1.0, 0.0
    ab = np.abs(nz)
    ord_ = np.argsort(ab)
    sa = ab[ord_]
    rk = np.empty(n)
    ta = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sa[j] - sa[i]) <= 1e-12:
            j += 1
        rk[ord_[i:j]] = 0.5 * (i + 1 + j)
        t = j - i
        if t > 1:
            ta += t * (t * t - 1)
        i = j
    wp = float(np.sum(rk[nz > 0]))
    wn = float(np.sum(rk[nz < 0]))
    rrb = (wp - wn) / (n * (n + 1) / 2.0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - ta / 2.0) / 24.0
    if var <= 0.0:
        return m, ci, 1.0, rrb
    z = (min(wp, wn) - mu) / math.sqrt(var)
    return m, ci, float(math.erfc(abs(z) / math.sqrt(2.0))), rrb


def _holm(ps: List[float]) -> List[float]:
    idx = sorted(enumerate(ps), key=lambda x: x[1])
    adj = [0.0] * len(ps)
    prev = 0.0
    for r, (i, p) in enumerate(idx):
        adj[i] = min(1.0, max(prev, p * (len(ps) - r)))
        prev = adj[i]
    return adj


def main() -> None:
    with open(MAIN_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())

    low_tasks = [(r["scenario"], r["architecture"], int(r["seed"])) for r in rows if float(r["survival_final_pct"]) <= 3.4]
    print(f"Recomputing CV for {len(low_tasks)} runs with <=1 survivor...", flush=True)

    updated: Dict[Tuple[str, str, int], Tuple[float, float]] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for scen, arch, seed, mcv, fcv, _ in ex.map(_rerun_cv, low_tasks):
            updated[(scen, arch, seed)] = (mcv, fcv)

    for r in rows:
        key = (r["scenario"], r["architecture"], int(r["seed"]))
        if key in updated:
            mcv, fcv = updated[key]
            r["mean_consensus_cv"] = f"{mcv:.6f}" if not math.isnan(mcv) else "nan"
            r["final_consensus_cv"] = f"{fcv:.6f}" if not math.isnan(fcv) else "nan"

    with open(MAIN_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Update ejor_main_summary.csv if it exists
    if SUM_CSV.exists():
        with open(SUM_CSV, newline="", encoding="utf-8") as f:
            s_rows = list(csv.DictReader(f))
            s_fields = list(s_rows[0].keys())
        for sr in s_rows:
            sub = [r for r in rows if r["scenario"] == sr["scenario"] and r["architecture"] == sr["architecture"]]
            cvs = [float(r["mean_consensus_cv"]) for r in sub if r["mean_consensus_cv"].lower() != "nan"]
            if "mean_consensus_cv_mean" in sr:
                sr["mean_consensus_cv_mean"] = f"{np.mean(cvs):.6f}"
                sr["mean_consensus_cv_sd"] = f"{np.std(cvs, ddof=1):.6f}"
            elif "mean_consensus_cv" in sr:
                sr["mean_consensus_cv"] = f"{np.mean(cvs):.6f}"
        with open(SUM_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=s_fields)
            w.writeheader()
            w.writerows(s_rows)

    lines: List[str] = ["=== RECOMPUTED CV MEANS & WILCOXON CONTRASTS (|V(t)| >= 2) ==="]
    scens = ["Baseline_Tight", "Famine_Pulse_4d", "Tech_Disruption", "Link_Failure_75", "Node_Outage_40"]
    archs = ["decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "decentralized_feedback", "centralized_benchmark"]
    for sc in scens:
        lines.append(f"\n[{sc}]")
        for ar in archs:
            sub = [r for r in rows if r["scenario"] == sc and r["architecture"] == ar]
            cvs = [float(r["mean_consensus_cv"]) for r in sub if r["mean_consensus_cv"].lower() != "nan"]
            lines.append(f"  {ar:24s}: CV = {np.mean(cvs):.3f} (n={len(cvs)})")
        fb_cv = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        ps, stats = [], []
        others = ["decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "centralized_benchmark"]
        for ar in others:
            ocv = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
            m, ci, p, rrb = _w_test(fb_cv, ocv)
            ps.append(p)
            stats.append((ar, m, ci, rrb))
        for (ar, m, ci, rrb), ph in zip(stats, _holm(ps)):
            lines.append(f"    FB vs {ar:22s}: dCV={m:+.4f}, p_Holm={ph:.3e}")

    # Switching & healing diagnostics for Damped FB across 5 scenarios (30 seeds each)
    lines.append("\n=== DAMPED FB SWITCHING & HEALING DIAGNOSTICS (30 seeds/scenario) ===")
    diag_tasks = [(sc, s) for sc in scens for s in range(100, 130)]
    diag_res: Dict[str, List[Tuple[int, int, int]]] = {sc: [] for sc in scens}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for sc, seed, sw, hl, n_ag in ex.map(_diag_fb, diag_tasks):
            diag_res[sc].append((sw, hl, n_ag))
    for sc in scens:
        sws = np.array([x[0] for x in diag_res[sc]])
        hls = np.array([x[1] for x in diag_res[sc]])
        nags = np.array([x[2] for x in diag_res[sc]])
        pct_runs_sw = 100.0 * np.mean(sws > 0)
        pct_agents_sw = 100.0 * np.mean(nags / 30.0)
        lines.append(f"  {sc:18s}: switches/run={sws.mean():.2f} (SD={sws.std(ddof=1):.2f}, {pct_runs_sw:.0f}% runs >=1 sw, {pct_agents_sw:.1f}% agents), heals/run={hls.mean():.2f}")

    out = "\n".join(lines)
    OUT_TXT.write_text(out, encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
