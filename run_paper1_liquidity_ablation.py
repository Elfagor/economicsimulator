"""Exploratory ablation of the composite Local-Liquidity package (10 seeds x 3 variants x 2 regimes = 60 sims):
  1. Static Floor Only (0.45 reserve factor, no EMA liquidity term, no precautionary accumulation)
  2. Dynamic EMA Only (0.55 * min(1, 0.85 * C) + 0.25 * C * d_k, no 0.45 static floor)
  3. Full Composite Package (0.45 + 0.55 * min(1, 0.85 * C) + 0.25 * C * d_k)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from sim_econ.engine import SimulationEngine
from sim_econ.metrics import summarize_history
from sim_econ.models import ItemSpec, ItemType
from sim_econ.presets import build_parametric_scenario
import sim_econ.pricing as _pricing
import sim_econ.engine as _engine_mod


def _run_ablation_one(task: Tuple[str, str, bool, int]) -> Dict[str, Any]:
    variant, r_label, eod_disc, seed = task
    items = [
        ItemSpec(0, "Cibo_3g", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(1, "Grano_15g", ItemType.GOOD, shelf_life_days=15.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Metallo_Inf", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(3, "Trasporto_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(4, "Cura_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
    ]
    cfg = build_parametric_scenario(
        num_agents=30,
        num_goods=3,
        num_services=2,
        production_qty=10.0,
        requirement_qty=1.0,
        deprivation_hours_z=72.0,
        num_days=40,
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
    cfg.resell_goods_by_anyone = True
    cfg.enable_service_eod_discount = eod_disc
    cfg.enable_commodity_money = True
    cfg.name = f"abl_{variant}_{r_label}_s{seed}"

    orig_val = _pricing.seller_valuation_for_payment
    orig_des = _pricing.compute_desire_level
    try:
        if variant == "Static_Floor_Only":
            cfg.commodity_money_sensitivity = 0.0
            def _des_static(state, item, c, score):
                return orig_des(state, item, c, 0.0)
            _engine_mod.compute_desire_level = _des_static
        elif variant == "Dynamic_EMA_Only":
            def _val_ema(seller, pay_item, hours_left, c, scores, seller_produces_service=False):
                base_v = orig_val(seller, pay_item, hours_left, c, scores, seller_produces_service)
                if not c.resell_goods_by_anyone or pay_item.item_type != ItemType.GOOD:
                    return base_v
                # Subtract the 0.45 static floor contribution when satiated
                from sim_econ.pricing import remaining_period_need
                unmet = max(0.0, remaining_period_need(seller, pay_item.item_id) - seller.inventory[pay_item.item_id])
                if unmet <= 1e-9:
                    dur = pay_item.effective_durability()
                    ref_v = max(pay_item.base_value, 0.5 * (pay_item.base_value + float(seller.ask_values[pay_item.item_id])))
                    score = float(scores[pay_item.item_id])
                    ema_only = ref_v * dur * (0.55 * min(1.0, score * c.commodity_money_sensitivity))
                    # Keep hoarder/EOD max if larger
                    other_c = dataclasses_other_max(seller, pay_item, hours_left, c, dur, ref_v, seller_produces_service)
                    return float(max(ema_only, other_c))
                return base_v
            _pricing.seller_valuation_for_payment = _val_ema

        hist = SimulationEngine(cfg).run()
    finally:
        _pricing.seller_valuation_for_payment = orig_val
        _engine_mod.compute_desire_level = orig_des

    sm = summarize_history(hist)
    final_w = hist.agent_wealth_value[-1]
    final_alive = hist.alive_mask[-1]
    init_prod = [ag.produced_item for ag in cfg.agents]
    g_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(30) if cfg.items[init_prod[i]].item_type == ItemType.GOOD]
    s_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(30) if cfg.items[init_prod[i]].item_type == ItemType.SERVICE]
    agg_g = 18.0 * float(np.mean(g_all))
    agg_s = 12.0 * float(np.mean(s_all))
    s_g = (agg_g / (agg_g + agg_s)) if (agg_g + agg_s) > 1e-9 else float("nan")
    return {
        "variant": variant,
        "regime": r_label,
        "seed": seed,
        "survival_pct": round(100.0 * sm["survival_rate"], 4),
        "mon_accept_pct": round(100.0 * sm["monetary_acceptance_share"], 4),
        "s_g": round(s_g, 4) if math.isfinite(s_g) else "",
    }


def dataclasses_other_max(seller, pay_item, hours_left, c, dur, ref_v, seller_produces_service) -> float:
    from sim_econ.models import AgentStrategy
    res = 0.0
    if seller.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY):
        res = max(res, ref_v * dur * (0.60 + 0.20 * min(2.0, seller.spec.markup_aggression)))
    if seller_produces_service and c.services_expire_eod and c.enable_service_eod_discount and hours_left <= max(2, c.hours_per_day // 4):
        eod_d = 1.0 - (hours_left / max(1, c.hours_per_day))
        res = max(res, ref_v * dur * (0.40 + 0.55 * eod_d))
    return res


def main(num_seeds: int = 10, out_dir: Path = Path("outputs/paper1_study")) -> None:
    variants = ["Static_Floor_Only", "Dynamic_EMA_Only", "Full_Package"]
    regimes = [("F101", False), ("F111", True)]
    tasks = [(v, r, eod, 400 + s) for v in variants for (r, eod) in regimes for s in range(num_seeds)]
    print(f"Running Local-Liquidity ablation ({len(tasks)} sims)...", flush=True)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(os.cpu_count() or 2, 8))) as ex:
        for fut in as_completed([ex.submit(_run_ablation_one, t) for t in tasks]):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r["variant"], r["regime"], r["seed"]))
    with (out_dir / "liquidity_ablation_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for v in variants:
        r101 = sorted([x for x in rows if x["variant"] == v and x["regime"] == "F101"], key=lambda x: x["seed"])
        r111 = sorted([x for x in rows if x["variant"] == v and x["regime"] == "F111"], key=lambda x: x["seed"])
        sv1, sv2 = np.mean([x["survival_pct"] for x in r101]), np.mean([x["survival_pct"] for x in r111])
        ac1, ac2 = np.mean([x["mon_accept_pct"] for x in r101]), np.mean([x["mon_accept_pct"] for x in r111])
        sg1 = np.nanmean([float(x["s_g"]) if x["s_g"] != "" else np.nan for x in r101])
        sg2 = np.nanmean([float(x["s_g"]) if x["s_g"] != "" else np.nan for x in r111])
        dsg = np.nanmean([float(b["s_g"]) - float(a["s_g"]) for a, b in zip(r101, r111) if a["s_g"] != "" and b["s_g"] != ""])
        print(f"  {v:18s}: Surv={sv1:.1f}%/{sv2:.1f}%, NC-Acc={ac1:.1f}%/{ac2:.1f}%, S_G={sg1:.3f}->{sg2:.3f} (EOD d={dsg:+.3f})")


if __name__ == "__main__":
    main()
