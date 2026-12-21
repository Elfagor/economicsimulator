"""Compact parametric sensitivity analysis for Paper 1 (network degree, deprivation horizon, hoarder share)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from run_paper1_experiments import _build_factorial_config
from sim_econ.engine import SimulationEngine
from sim_econ.metrics import summarize_history
from sim_econ.models import ItemType


SENSITIVITY_GRID: List[Tuple[str, int, float, float]] = [
    ("Baseline (k_init=4, z=72h, h=20%)", 5, 72.0, 0.20),
    ("Sparse Net (k_init=2, param=3)",    3, 72.0, 0.20),
    ("Dense Net (k_init=8, param=8)",     8, 72.0, 0.20),
    ("Short Horizon (z=48h)",             5, 48.0, 0.20),
    ("Long Horizon (z=96h)",              5, 96.0, 0.20),
    ("No Hoarders (h=0%)",                5, 72.0, 0.00),
    ("High Hoarders (h=40%)",             5, 72.0, 0.40),
]

REGIMES: List[Tuple[str, bool]] = [
    ("F101_NoDisc_Mon", False),
    ("F111_Disc_Mon",   True),
]


def _run_one(task: Tuple[str, int, float, float, str, bool, int]) -> Dict[str, Any]:
    s_label, net_k, z_h, h_share, r_label, eod_disc, seed = task
    cfg = _build_factorial_config(
        label=r_label,
        resell_goods=True,
        service_eod_discount=eod_disc,
        commodity_money=True,
        n_agents=30,
        num_days=40,
        seed=seed,
    )
    # Apply sensitivity overrides cleanly
    from sim_econ.presets import build_parametric_scenario
    items = cfg.items
    cfg = build_parametric_scenario(
        num_agents=30,
        num_goods=3,
        num_services=2,
        production_qty=10.0,
        requirement_qty=1.0,
        deprivation_hours_z=z_h,
        num_days=40,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=net_k,
        neighbors_contacted_per_hour=4,
        hoarder_share=h_share,
        intermediary_share=0.0,
        enable_reconversion=False,
        enable_learning=False,
        record_agent_item_tensors=False,
        seed=seed,
    )
    cfg.items = items
    cfg.resell_goods_by_anyone = True
    cfg.enable_service_eod_discount = eod_disc
    cfg.enable_commodity_money = True
    cfg.name = f"{s_label}_{r_label}_s{seed}"

    hist = SimulationEngine(cfg).run()
    sm = summarize_history(hist)
    final_w = hist.agent_wealth_value[-1]
    final_alive = hist.alive_mask[-1]
    init_prod = [ag.produced_item for ag in cfg.agents]

    g_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(30) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.GOOD]
    s_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(30) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.SERVICE]
    agg_g = 18.0 * (float(np.mean(g_all)) if g_all else 0.0)
    agg_s = 12.0 * (float(np.mean(s_all)) if s_all else 0.0)
    s_g = (agg_g / (agg_g + agg_s)) if (agg_g + agg_s) > 1e-9 else float("nan")

    return {
        "scenario": s_label,
        "regime": r_label,
        "seed": seed,
        "survival_pct": 100.0 * sm["survival_rate"],
        "mon_accept_pct": 100.0 * sm["monetary_acceptance_share"],
        "s_g": s_g,
    }


def main(num_seeds: int = 10, out_dir: Path = Path("outputs/paper1_study")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (s_label, net_k, z_h, h_share, r_label, eod_disc, 200 + s)
        for (s_label, net_k, z_h, h_share) in SENSITIVITY_GRID
        for (r_label, eod_disc) in REGIMES
        for s in range(num_seeds)
    ]
    print(f"Running Paper 1 sensitivity analysis ({len(tasks)} sims: {len(SENSITIVITY_GRID)} configs x {len(REGIMES)} regimes x {num_seeds} seeds)...", flush=True)
    rows: List[Dict[str, Any]] = []
    max_workers = max(1, min(os.cpu_count() or 2, 8))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r["scenario"], r["regime"], r["seed"]))
    with (out_dir / "sensitivity_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_sr: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        by_sr.setdefault((r["scenario"], r["regime"]), []).append(r)

    summary: List[Dict[str, Any]] = []
    for s_label, _, _, _ in SENSITIVITY_GRID:
        r101 = sorted(by_sr[(s_label, "F101_NoDisc_Mon")], key=lambda x: x["seed"])
        r111 = sorted(by_sr[(s_label, "F111_Disc_Mon")], key=lambda x: x["seed"])
        surv101 = np.mean([x["survival_pct"] for x in r101])
        surv111 = np.mean([x["survival_pct"] for x in r111])
        acc101 = np.mean([x["mon_accept_pct"] for x in r101])
        acc111 = np.mean([x["mon_accept_pct"] for x in r111])
        sg101_arr = np.array([x["s_g"] for x in r101], dtype=float)
        sg111_arr = np.array([x["s_g"] for x in r111], dtype=float)
        mask = np.isfinite(sg101_arr) & np.isfinite(sg111_arr)
        sg101 = float(np.nanmean(sg101_arr))
        sg111 = float(np.nanmean(sg111_arr))
        dsg = float(np.mean(sg111_arr[mask] - sg101_arr[mask])) if np.any(mask) else float("nan")
        summary.append({
            "scenario": s_label,
            "seeds": num_seeds,
            "surv_f101": round(float(surv101), 1),
            "surv_f111": round(float(surv111), 1),
            "acc_f101": round(float(acc101), 1),
            "acc_f111": round(float(acc111), 1),
            "sg_f101": round(sg101, 3) if math.isfinite(sg101) else "",
            "sg_f111": round(sg111, 3) if math.isfinite(sg111) else "",
            "delta_sg_eod": round(dsg, 3) if math.isfinite(dsg) else "",
        })

    with (out_dir / "sensitivity_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("Sensitivity summary:")
    for s in summary:
        print(f"  {s['scenario']}: Surv={s['surv_f101']}%/{s['surv_f111']}%, NC-Acc={s['acc_f101']}%/{s['acc_f111']}%, S_G={s['sg_f101']}->{s['sg_f111']} (d={s['delta_sg_eod']:+.3f})")


if __name__ == "__main__":
    main()
