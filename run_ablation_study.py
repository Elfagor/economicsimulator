"""Studio sperimentale di ablazione (confronti controllati A/B) per analisi e paper."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Dict, List
import numpy as np

from sim_econ.config import SimulationConfig
from sim_econ.engine import SimulationEngine
from sim_econ.exporters import export_csv_json
from sim_econ.metrics import summarize_history
from sim_econ.plotting import generate_all_plots
from sim_econ.presets import preset_cascade_reconversion, preset_complex_full, preset_endogenous_money


def _make_inequality_base(seed: int, days: int = 25) -> SimulationConfig:
    cfg = preset_complex_full(num_days=days, num_agents=20, seed=seed)
    # Imposta propensioni eterogenee alla ribellione (0.25..0.85) per studiare stress e rivolte
    rng = np.random.default_rng(seed + 100)
    for ag in cfg.agents:
        ag.rebellion_propensity = float(np.round(rng.uniform(0.30, 0.85), 2))
    cfg.enable_altruism = False
    cfg.enable_wealth_redistribution = False
    cfg.enable_rebellion = False
    return cfg


def run_study(seeds: List[int] | None = None, out_root: Path = Path("outputs/paper_study")) -> None:
    if seeds is None:
        seeds = [11, 22, 33]
    out_root.mkdir(parents=True, exist_ok=True)

    experiments: List[tuple[str, Callable[[int], SimulationConfig]]] = [
        ("E1_LaissezFaire", lambda s: _make_inequality_base(s)),
        ("E2_Altruismo", lambda s: _with(_make_inequality_base(s), enable_altruism=True, altruism_gift_fraction=0.30)),
        ("E3_Ridistribuzione", lambda s: _with(_make_inequality_base(s), enable_wealth_redistribution=True, redistribution_rate=0.20, redistribution_interval_days=1)),
        ("E4_Ribellione_NoRidistrib", lambda s: _with(_make_inequality_base(s), enable_rebellion=True, rebellion_stress_threshold=0.45, rebellion_seize_fraction=0.40)),
        ("E5_Ridistrib_Piu_Ribellione", lambda s: _with(_make_inequality_base(s), enable_wealth_redistribution=True, redistribution_rate=0.20, enable_rebellion=True, rebellion_stress_threshold=0.45, rebellion_seize_fraction=0.40)),
        ("E6_Riconversione_OFF", lambda s: preset_cascade_reconversion(num_days=25, enable_reconversion=False, seed=s)),
        ("E7_Riconversione_ON", lambda s: preset_cascade_reconversion(num_days=25, enable_reconversion=True, seed=s)),
        ("E8_MonetaMerce_OFF", lambda s: _with(preset_endogenous_money(num_days=25, seed=s), enable_commodity_money=False)),
        ("E9_MonetaMerce_ON", lambda s: _with(preset_endogenous_money(num_days=25, seed=s), enable_commodity_money=True)),
    ]

    rows: List[Dict[str, Any]] = []
    print(f"{'Esperimento':<30} | {'Vivi%':>6} | {'Scambi':>7} | {'Gini':>6} | {'Stress':>6} | {'Ribell':>6} | {'Aiuti':>5} | {'Ridist':>7} | {'Moneta':<14}")
    print("-" * 112)

    for exp_name, builder in experiments:
        summaries = []
        for idx, s in enumerate(seeds):
            cfg = builder(s)
            cfg.name = f"{exp_name}_seed{s}"
            hist = SimulationEngine(cfg).run()
            sm = summarize_history(hist)
            summaries.append(sm)
            if idx == 0:
                exp_dir = out_root / exp_name
                generate_all_plots(hist, cfg, exp_dir)
                export_csv_json(hist, cfg, exp_dir)

        mean_surv = float(np.mean([x["survival_rate"] for x in summaries])) * 100.0
        mean_trades = float(np.mean([x["total_trades"] for x in summaries]))
        mean_gini = float(np.mean([x["final_gini_wealth"] for x in summaries]))
        mean_stress = float(np.mean([x["mean_stress"] for x in summaries]))
        mean_reb = float(np.mean([x["total_rebellions"] for x in summaries]))
        mean_aid = float(np.mean([x["total_aid_gifts"] for x in summaries]))
        mean_red = float(np.mean([x["total_redistributed_units"] for x in summaries]))
        money = summaries[0]["emergent_commodity_money"] or "-"

        print(
            f"{exp_name:<30} | {mean_surv:5.1f}% | {mean_trades:7.1f} | {mean_gini:6.3f} | "
            f"{mean_stress:6.3f} | {mean_reb:6.1f} | {mean_aid:5.1f} | {mean_red:7.1f} | {money:<14}"
        )
        rows.append({
            "experiment": exp_name,
            "seeds": len(seeds),
            "survival_pct": round(mean_surv, 2),
            "mean_trades": round(mean_trades, 2),
            "mean_gini": round(mean_gini, 4),
            "mean_stress": round(mean_stress, 4),
            "mean_rebellions": round(mean_reb, 2),
            "mean_aid_gifts": round(mean_aid, 2),
            "mean_redistributed_units": round(mean_red, 2),
            "sample_commodity_money": money,
        })

    csv_path = out_root / "ablation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nTabella comparativa salvata in: {csv_path.resolve()}")


def _with(cfg: SimulationConfig, **kwargs: Any) -> SimulationConfig:
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


if __name__ == "__main__":
    run_study()
