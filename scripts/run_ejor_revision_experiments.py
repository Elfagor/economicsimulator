"""Run EJOR revision experiments: 6-arm causal ablation, sparse-graph centralized benchmark, and Erdős-Rényi topology."""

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

from sim_control.controllers import run_ejor_trial
from sim_control.disturbances import LinkFailure, SupplyShock

OUT_DIR = ROOT / "outputs" / "ejor_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(100, 130))


def _disturbances(scenario: str) -> Tuple[List[Any], int | None]:
    if scenario == "baseline":
        return [], None
    if scenario == "famine":
        return [SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)], 240
    if scenario == "link_failure":
        return [LinkFailure(trigger_step=240, drop_fraction=0.75, rng_seed=999)], 240
    raise ValueError(scenario)


def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
    dist, shock_step = _disturbances(task["scenario"])
    res = run_ejor_trial(
        architecture=task["architecture"],
        seed=task["seed"],
        num_agents=30,
        num_days=40,
        network_param_k=4,
        production_qty=6.5,
        disturbances=dist,
        shock_step=shock_step,
        network_topology=task.get("network_topology", "watts_strogatz"),
        controller_kwargs=task.get("controller_kwargs"),
    )
    res["campaign"] = task["campaign"]
    res["arm"] = task["arm"]
    res["scenario"] = task["scenario"]
    res["network_topology"] = task.get("network_topology", "watts_strogatz")
    return res


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def _paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    diff = x - y
    mean_d = float(np.mean(diff))
    ci_half = float(1.96 * np.std(diff, ddof=1) / np.sqrt(len(diff)))
    nz = diff[np.abs(diff) > 1e-12]
    n = len(nz)
    if n == 0:
        return mean_d, ci_half, 1.0, 0.0
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz)
    sorted_abs = abs_nz[order]
    ranks = np.empty(n, dtype=float)
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_abs[j] - sorted_abs[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t_len = j - i
        if t_len > 1:
            tie_adj += t_len * (t_len * t_len - 1)
        i = j
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    r_rb = (w_pos - w_neg) / (n * (n + 1) / 2.0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - tie_adj / 2.0) / 24.0
    if var <= 0.0:
        return mean_d, ci_half, 1.0, float(r_rb)
    z = (min(w_pos, w_neg) - mu) / math.sqrt(var)
    p = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return mean_d, ci_half, p, float(r_rb)


def main() -> None:
    tasks: List[Dict[str, Any]] = []

    # A. 6-arm causal ablation under Famine Pulse (4d)
    ablation_arms = [
        ("1_Reactive", "decentralized_reactive", None),
        ("2_Healing_Only", "decentralized_feedback", {"enable_healing": True, "enable_reconfig": False}),
        ("3_Reconfig_Raw", "decentralized_feedback", {"enable_healing": False, "enable_reconfig": True, "anti_herding": False, "switch_prob": 1.0, "cooldown_hours": 0}),
        ("4_Reconfig_AntiHerd", "decentralized_feedback", {"enable_healing": False, "enable_reconfig": True, "anti_herding": True, "switch_prob": 1.0, "cooldown_hours": 0}),
        ("5_Reconfig_Damped", "decentralized_feedback", {"enable_healing": False, "enable_reconfig": True, "anti_herding": True, "switch_prob": 0.35, "cooldown_hours": 24}),
        ("6_Full_Damped_FB", "decentralized_feedback", {"enable_healing": True, "enable_reconfig": True, "anti_herding": True, "switch_prob": 0.35, "cooldown_hours": 24}),
    ]
    for arm, arch, kw in ablation_arms:
        for s in SEEDS:
            tasks.append({"campaign": "ablation", "arm": arm, "architecture": arch, "scenario": "famine", "seed": s, "controller_kwargs": kw})

    # B. Sparse-graph centralized benchmark
    for scen in ("baseline", "famine", "link_failure"):
        for s in SEEDS:
            tasks.append({"campaign": "sparse_central", "arm": "Centralized_Sparse", "architecture": "centralized_sparse", "scenario": scen, "seed": s})

    # C. Erdos-Renyi topology comparison (mean degree 4)
    for scen in ("baseline", "famine"):
        for arm, arch in (("ER_Reactive", "decentralized_reactive"), ("ER_Damped_FB", "decentralized_feedback")):
            for s in SEEDS:
                tasks.append({"campaign": "er_topology", "arm": arm, "architecture": arch, "scenario": scen, "seed": s, "network_topology": "erdos_renyi"})

    print(f"Launching {len(tasks)} revision simulations across {os.cpu_count()} CPUs...", flush=True)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(10, max(1, (os.cpu_count() or 4) - 2))) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 60 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)}", flush=True)

    rows.sort(key=lambda r: (r["campaign"], r["scenario"], r["arm"], r["seed"]))
    raw_path = OUT_DIR / "ejor_revision_raw.csv"
    fieldnames = ["campaign", "scenario", "arm", "architecture", "network_topology", "seed", "survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"]
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    summary_lines: List[str] = []

    # Summarize Ablation
    summary_lines.append("=== CAMPAIGN A: 6-ARM CAUSAL ABLATION (Famine Pulse 4d, N=30, 30 seeds) ===")
    arm_data: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["campaign"] == "ablation":
            arm_data.setdefault(r["arm"], []).append(r)
    for arm in sorted(arm_data.keys()):
        rs = sorted(arm_data[arm], key=lambda x: x["seed"])
        surv = np.array([x["survival_final_pct"] for x in rs])
        cv = np.array([x["mean_consensus_cv"] for x in rs])
        tr = np.array([x["mean_trades_per_hour"] for x in rs])
        vm = np.array([x["mean_viability_margin"] for x in rs])
        summary_lines.append(f"{arm:22s} | Surv={surv.mean():5.1f} +- {surv.std(ddof=1):4.1f}% | CV={cv.mean():.3f} | Trades/h={tr.mean():.2f} | VM={vm.mean():.3f}")

    full_surv = np.array([x["survival_final_pct"] for x in sorted(arm_data["6_Full_Damped_FB"], key=lambda x: x["seed"])])
    full_cv = np.array([x["mean_consensus_cv"] for x in sorted(arm_data["6_Full_Damped_FB"], key=lambda x: x["seed"])])
    p_s_list, p_c_list, labels, stats_s, stats_c = [], [], [], [], []
    for arm in ("1_Reactive", "2_Healing_Only", "3_Reconfig_Raw", "4_Reconfig_AntiHerd", "5_Reconfig_Damped"):
        rs = sorted(arm_data[arm], key=lambda x: x["seed"])
        s_arr = np.array([x["survival_final_pct"] for x in rs])
        c_arr = np.array([x["mean_consensus_cv"] for x in rs])
        ms, cis, ps, rbs = _paired_wilcoxon(full_surv, s_arr)
        mc, cic, pc, rbc = _paired_wilcoxon(full_cv, c_arr)
        labels.append(arm)
        stats_s.append((ms, cis, rbs))
        stats_c.append((mc, cic, rbc))
        p_s_list.append(ps)
        p_c_list.append(pc)
    adj_ps = _holm(p_s_list)
    adj_pc = _holm(p_c_list)
    summary_lines.append("--- Paired Contrasts (Full_Damped_FB vs Arm, Holm m=5) ---")
    for lbl, (ms, cis, rbs), ps, (mc, cic, rbc), pc in zip(labels, stats_s, adj_ps, stats_c, adj_pc):
        summary_lines.append(f"Full vs {lbl:20s} | dSurv={ms:+6.2f} +- {cis:5.2f} pp (r_rb={rbs:+.2f}, p_Holm={ps:.3e}) | dCV={mc:+.4f} (p_Holm={pc:.3e})")

    # Summarize Sparse Centralized
    summary_lines.append("\n=== CAMPAIGN B: SPARSE-GRAPH CENTRALIZED BENCHMARK (N=30, 30 seeds) ===")
    for scen in ("baseline", "famine", "link_failure"):
        rs = [r for r in rows if r["campaign"] == "sparse_central" and r["scenario"] == scen]
        surv = np.array([x["survival_final_pct"] for x in rs])
        cv = np.array([x["mean_consensus_cv"] for x in rs])
        tr = np.array([x["mean_trades_per_hour"] for x in rs])
        vm = np.array([x["mean_viability_margin"] for x in rs])
        msgs = np.array([x["total_comm_messages"] for x in rs])
        summary_lines.append(f"{scen:14s} | Surv={surv.mean():5.1f} +- {surv.std(ddof=1):4.1f}% | CV={cv.mean():.3f} | Trades/h={tr.mean():.2f} | VM={vm.mean():.3f} | Msgs={msgs.mean():,.0f}")

    # Summarize ER Topology
    summary_lines.append("\n=== CAMPAIGN C: ERDOS-RENYI TOPOLOGY (k_init=4, N=30, 30 seeds) ===")
    for scen in ("baseline", "famine"):
        er_reac = sorted([r for r in rows if r["campaign"] == "er_topology" and r["scenario"] == scen and r["arm"] == "ER_Reactive"], key=lambda x: x["seed"])
        er_fb = sorted([r for r in rows if r["campaign"] == "er_topology" and r["scenario"] == scen and r["arm"] == "ER_Damped_FB"], key=lambda x: x["seed"])
        sr = np.array([x["survival_final_pct"] for x in er_reac])
        sf = np.array([x["survival_final_pct"] for x in er_fb])
        cr = np.array([x["mean_consensus_cv"] for x in er_reac])
        cf = np.array([x["mean_consensus_cv"] for x in er_fb])
        ms, cis, ps, rbs = _paired_wilcoxon(sf, sr)
        summary_lines.append(f"{scen:10s} ER_Reactive : Surv={sr.mean():5.1f} +- {sr.std(ddof=1):4.1f}% | CV={cr.mean():.3f}")
        summary_lines.append(f"{scen:10s} ER_Damped_FB: Surv={sf.mean():5.1f} +- {sf.std(ddof=1):4.1f}% | CV={cf.mean():.3f} | vs Reactive: dSurv={ms:+.2f} +- {cis:.2f} pp (r_rb={rbs:+.2f}, p={ps:.3e})")

    out_txt = "\n".join(summary_lines)
    (OUT_DIR / "ejor_revision_summary.txt").write_text(out_txt, encoding="utf-8")
    print("\n" + out_txt)


if __name__ == "__main__":
    main()
