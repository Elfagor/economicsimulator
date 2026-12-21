"""Paper 1 Experimental Campaign: Constrained 6-Cell Factorial Design.

Evaluates 6 structurally valid cells of a 2x2x2 ontological factorial design:
  - Resalability of goods (resell_goods_by_anyone: OFF vs ON)
  - End-of-day service bargaining decay (enable_service_eod_discount: OFF vs ON)
  - Endogenous commodity money (enable_commodity_money: OFF vs ON; defined only when Resell=ON)

Outputs (in outputs/paper1_study/):
  - factorial_raw.csv: per-seed raw metrics (aggregate_goods_wealth_share, NaN-safe Gini/HHI/G-S ratio,
                       actual producer counts n_goods_agents/n_serv_agents, non-consumption acceptance)
  - factorial_summary.csv: per-cell Mean, SD, 95% CI, Median (IQR), N/A when n_pos < 5
  - planned_contrasts.csv: 5 planned paired contrasts with Wilcoxon p, Holm-Bonferroni p,
                           95% CI of paired difference, and matched rank-biserial r_rb
  - exploratory_interactions.csv: EOD x Local Liquidity diff-in-diff interaction (46 complete seeds)
  - paper1_tables.md: publication-ready Markdown summary tables
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from sim_econ.engine import SimulationEngine
from sim_econ.metrics import summarize_history
from sim_econ.models import ItemSpec, ItemType
from sim_econ.presets import build_parametric_scenario

try:
    from scipy import stats as _sp_stats  # type: ignore
except ImportError:
    _sp_stats = None


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def paired_wilcoxon_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank test across matched seeds (NaN-safe)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    diff = diff[np.abs(diff) > 1e-12]
    n = diff.size
    if n == 0:
        return 1.0
    if _sp_stats is not None:
        try:
            res = _sp_stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            return float(res.pvalue)
        except Exception:
            pass
    abs_d = np.abs(diff)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        t_cnt = j - i
        if t_cnt > 1:
            tie_corr += t_cnt ** 3 - t_cnt
        i = j
    w_plus = float(np.sum(ranks[diff > 0]))
    mu = n * (n + 1.0) / 4.0
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = max(0.0, (abs(w_plus - mu) - 0.5) / math.sqrt(var_w))
    return float(min(1.0, max(0.0, 2.0 * (1.0 - _norm_cdf(z)))))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _ci95(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0.0
    return float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


FACTORIAL_CELLS: List[Tuple[str, bool, bool, bool]] = [
    ("F000_NoResell_NoDisc_NoMon", False, False, False),
    ("F010_NoResell_Disc_NoMon",   False, True,  False),
    ("F100_Resell_NoDisc_NoMon",   True,  False, False),
    ("F110_Resell_Disc_NoMon",     True,  True,  False),
    ("F101_Resell_NoDisc_Mon",     True,  False, True),
    ("F111_Resell_Disc_Mon",       True,  True,  True),
]

PLANNED_CONTRASTS: List[Tuple[str, str, str]] = [
    ("Resell (No EOD)",       "F100_Resell_NoDisc_NoMon", "F000_NoResell_NoDisc_NoMon"),
    ("Resell (With EOD)",     "F110_Resell_Disc_NoMon",   "F010_NoResell_Disc_NoMon"),
    ("Money (No EOD)",        "F101_Resell_NoDisc_Mon",   "F100_Resell_NoDisc_NoMon"),
    ("Money (With EOD)",      "F111_Resell_Disc_Mon",     "F110_Resell_Disc_NoMon"),
    ("EOD Disc (Under Mon)",  "F111_Resell_Disc_Mon",     "F101_Resell_NoDisc_Mon"),
]


def _build_factorial_config(
    label: str,
    resell_goods: bool,
    service_eod_discount: bool,
    commodity_money: bool,
    n_agents: int,
    num_days: int,
    seed: int,
) -> Any:
    items = [
        ItemSpec(0, "Cibo_3g", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(1, "Grano_15g", ItemType.GOOD, shelf_life_days=15.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Metallo_Inf", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(3, "Trasporto_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(4, "Cura_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
    ]
    cfg = build_parametric_scenario(
        num_agents=n_agents,
        num_goods=3,
        num_services=2,
        production_qty=10.0,
        requirement_qty=1.0,
        deprivation_hours_z=72.0,
        num_days=num_days,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=5,
        neighbors_contacted_per_hour=4,
        hoarder_share=0.20,
        intermediary_share=0.0,
        enable_reconversion=False,
        enable_learning=False,
        record_agent_item_tensors=False,
        seed=seed,
    )
    cfg.items = items
    cfg.resell_goods_by_anyone = resell_goods
    cfg.enable_service_eod_discount = service_eod_discount
    cfg.enable_commodity_money = commodity_money
    cfg.name = f"{label}_s{seed}"
    return cfg


def _worker_run(task: Tuple[str, bool, bool, bool, int, int, int]) -> Dict[str, Any]:
    label, resell_goods, service_eod_discount, commodity_money, n_agents, num_days, seed = task
    cfg = _build_factorial_config(label, resell_goods, service_eod_discount, commodity_money, n_agents, num_days, seed)
    t0 = time.perf_counter()
    hist = SimulationEngine(cfg).run()
    elapsed = time.perf_counter() - t0
    sm = summarize_history(hist)

    final_w = hist.agent_wealth_value[-1]
    final_alive = hist.alive_mask[-1]
    init_prod = [ag.produced_item for ag in cfg.agents]

    g_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(n_agents) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.GOOD]
    s_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(n_agents) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.SERVICE]

    gw_all = float(np.mean(g_all)) if g_all else 0.0
    sw_all = float(np.mean(s_all)) if s_all else 0.0
    agg_g = float(len(g_all)) * gw_all
    agg_s = float(len(s_all)) * sw_all
    tot_agg = agg_g + agg_s
    agg_goods_share = (agg_g / tot_agg) if tot_agg > 1e-9 else float("nan")
    gs_ratio = (gw_all / sw_all) if sw_all > 1e-9 else float("nan")

    return {
        "treatment": label,
        "resell_goods": int(resell_goods),
        "service_eod_discount": int(service_eod_discount),
        "commodity_money": int(commodity_money),
        "n_agents": n_agents,
        "num_days": num_days,
        "seed": seed,
        "survival_pct": round(100.0 * sm["survival_rate"], 4),
        "total_trades": sm["total_trades"],
        "mon_accept_pct": round(100.0 * sm["monetary_acceptance_share"], 4),
        "mon_hhi": round(sm["monetary_hhi"], 4) if math.isfinite(sm["monetary_hhi"]) else "",
        "mon_dom_good": sm["monetary_dominant_good"] or "None",
        "mon_agents_pct": round(sm["monetary_accepting_agents_pct"], 2),
        "mon_persist_pct": round(sm["monetary_persistence_pct"], 2) if math.isfinite(sm["monetary_persistence_pct"]) else "",
        "gini_alive": round(sm["final_gini_wealth"], 4) if math.isfinite(sm["final_gini_wealth"]) else "",
        "gini_all": round(sm["final_gini_wealth_all"], 4) if math.isfinite(sm["final_gini_wealth_all"]) else "",
        "n_goods_agents": len(g_all),
        "n_serv_agents": len(s_all),
        "goods_w_all": round(gw_all, 4),
        "serv_w_all": round(sw_all, 4),
        "aggregate_goods_wealth_share": round(agg_goods_share, 4) if math.isfinite(agg_goods_share) else "",
        "gs_ratio_all": round(gs_ratio, 4) if math.isfinite(gs_ratio) else "",
        "elapsed_s": round(elapsed, 3),
    }


def _to_float_arr(rows: List[Dict[str, Any]], key: str) -> np.ndarray:
    return np.array([float(r[key]) if r[key] != "" else float("nan") for r in rows], dtype=float)


def run_campaign(n_agents: int = 30, num_days: int = 40, num_seeds: int = 50, out_dir: Path = Path("outputs/paper1_study")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (label, resell, disc, mon, n_agents, num_days, 100 + s)
        for (label, resell, disc, mon) in FACTORIAL_CELLS
        for s in range(num_seeds)
    ]
    print(f"Running Paper 1 Constrained 6-Cell Factorial: {len(tasks)} sims ({len(FACTORIAL_CELLS)} cells x {num_seeds} seeds, N={n_agents}, {num_days}d)...", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    max_workers = max(1, min(os.cpu_count() or 2, 8))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_run, t) for t in tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done_cnt += 1
            if done_cnt % 60 == 0 or done_cnt == len(tasks):
                print(f"  Progress: {done_cnt}/{len(tasks)} ({100.0*done_cnt/len(tasks):.0f}%) in {time.perf_counter()-t0:.1f}s", flush=True)

    rows.sort(key=lambda r: (r["treatment"], r["seed"]))
    with (out_dir / "factorial_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    from recompute_paper1_stats import recompute_from_dir
    recompute_from_dir(out_dir)
    print(f"Done in {time.perf_counter() - t0:.1f}s. Results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, default=30)
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--out-dir", type=str, default="outputs/paper1_study")
    args = parser.parse_args()
    run_campaign(n_agents=args.agents, num_days=args.days, num_seeds=args.seeds, out_dir=Path(args.out_dir))
