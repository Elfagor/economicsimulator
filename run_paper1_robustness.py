"""Extended JEIC Robustness Suite: Population Scale (N=60, N=100), Alternative Topology (Erdos-Renyi),
and Pure Initial Degree Isolation (with fixed referral cap = 15).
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


# (scenario_label, n_agents, topology, net_k_param, fixed_referral_cap_or_None)
ROBUSTNESS_CONFIGS: List[Tuple[str, int, str, int, int | None]] = [
    ("Scale N=60 (WS, k_init=4)",       60,  "watts_strogatz", 5, None),
    ("Scale N=100 (WS, k_init=4)",      100, "watts_strogatz", 5, None),
    ("Alt. Topology (Erdos-Renyi k=4)", 30,  "erdos_renyi",    4, None),
    ("Pure Sparse (WS k_init=2, cap=15)", 30, "watts_strogatz", 3, 15),
    ("Pure Dense (WS k_init=8, cap=15)",  30, "watts_strogatz", 8, 15),
]

REGIMES: List[Tuple[str, bool, bool]] = [
    ("F100_Resell_NoMon", False, False),
    ("F101_NoDisc_Mon",   False, True),
    ("F111_Disc_Mon",     True,  True),
]


def _run_one(task: Tuple[str, int, str, int, int | None, str, bool, bool, int]) -> Dict[str, Any]:
    s_label, n_agents, topo, net_k, fixed_cap, r_label, eod_disc, mon, seed = task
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
        num_days=40,
        central_market=False,
        network_topology=topo,
        network_param_k=net_k,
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
    cfg.enable_commodity_money = mon
    cfg.name = f"{s_label}_{r_label}_s{seed}"

    eng = SimulationEngine(cfg)
    if fixed_cap is not None:
        # Isolate pure initial degree by fixing dynamic referral degree cap = 15
        orig_ask = eng.network.ask_referrals
        def _capped_ask(asker_id, neighbor_id, item_id, states):
            orig_k = eng.network.config.network_param_k
            eng.network.config.network_param_k = fixed_cap // 3
            try:
                orig_ask(asker_id, neighbor_id, item_id, states)
            finally:
                eng.network.config.network_param_k = orig_k
        eng.network.ask_referrals = _capped_ask  # type: ignore[method-assign]

    hist = eng.run()
    sm = summarize_history(hist)
    final_w = hist.agent_wealth_value[-1]
    final_alive = hist.alive_mask[-1]
    init_prod = [ag.produced_item for ag in cfg.agents]

    g_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(n_agents) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.GOOD]
    s_all = [float(final_w[i]) if final_alive[i] else 0.0 for i in range(n_agents) if init_prod[i] is not None and cfg.items[init_prod[i]].item_type == ItemType.SERVICE]
    agg_g = float(len(g_all)) * (float(np.mean(g_all)) if g_all else 0.0)
    agg_s = float(len(s_all)) * (float(np.mean(s_all)) if s_all else 0.0)
    s_g = (agg_g / (agg_g + agg_s)) if (agg_g + agg_s) > 1e-9 else float("nan")

    return {
        "scenario": s_label,
        "regime": r_label,
        "n_agents": n_agents,
        "topology": topo,
        "seed": seed,
        "survival_pct": round(100.0 * sm["survival_rate"], 4),
        "mon_accept_pct": round(100.0 * sm["monetary_acceptance_share"], 4),
        "s_g": round(s_g, 4) if math.isfinite(s_g) else "",
    }


def main(num_seeds: int = 10, out_dir: Path = Path("outputs/paper1_study")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (s_label, n_ag, topo, nk, cap, r_label, eod, mon, 300 + s)
        for (s_label, n_ag, topo, nk, cap) in ROBUSTNESS_CONFIGS
        for (r_label, eod, mon) in REGIMES
        for s in range(num_seeds)
    ]
    print(f"Running JEIC robustness suite ({len(tasks)} sims: {len(ROBUSTNESS_CONFIGS)} configs x {len(REGIMES)} regimes x {num_seeds} seeds)...", flush=True)
    rows: List[Dict[str, Any]] = []
    max_workers = max(1, min(os.cpu_count() or 2, 8))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r["scenario"], r["regime"], r["seed"]))
    with (out_dir / "robustness_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_sr: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        by_sr.setdefault((r["scenario"], r["regime"]), []).append(r)

    summary: List[Dict[str, Any]] = []
    for s_label, n_ag, topo, _, _ in ROBUSTNESS_CONFIGS:
        r100 = sorted(by_sr[(s_label, "F100_Resell_NoMon")], key=lambda x: x["seed"])
        r101 = sorted(by_sr[(s_label, "F101_NoDisc_Mon")], key=lambda x: x["seed"])
        r111 = sorted(by_sr[(s_label, "F111_Disc_Mon")], key=lambda x: x["seed"])

        surv100 = float(np.mean([x["survival_pct"] for x in r100]))
        surv101 = float(np.mean([x["survival_pct"] for x in r101]))
        surv111 = float(np.mean([x["survival_pct"] for x in r111]))
        acc101 = float(np.mean([x["mon_accept_pct"] for x in r101]))
        acc111 = float(np.mean([x["mon_accept_pct"] for x in r111]))

        sg100_arr = np.array([float(x["s_g"]) if x["s_g"] != "" else np.nan for x in r100])
        sg101_arr = np.array([float(x["s_g"]) if x["s_g"] != "" else np.nan for x in r101])
        sg111_arr = np.array([float(x["s_g"]) if x["s_g"] != "" else np.nan for x in r111])

        sg100 = float(np.nanmean(sg100_arr))
        sg101 = float(np.nanmean(sg101_arr))
        sg111 = float(np.nanmean(sg111_arr))
        mask_eod = np.isfinite(sg101_arr) & np.isfinite(sg111_arr)
        dsg_eod = float(np.mean(sg111_arr[mask_eod] - sg101_arr[mask_eod])) if np.any(mask_eod) else float("nan")

        summary.append({
            "scenario": s_label,
            "seeds": num_seeds,
            "surv_f100": round(surv100, 1),
            "surv_f101": round(surv101, 1),
            "surv_f111": round(surv111, 1),
            "acc_f101": round(acc101, 1),
            "acc_f111": round(acc111, 1),
            "sg_f100": round(sg100, 3) if math.isfinite(sg100) else "",
            "sg_f101": round(sg101, 3) if math.isfinite(sg101) else "",
            "sg_f111": round(sg111, 3) if math.isfinite(sg111) else "",
            "delta_sg_eod": round(dsg_eod, 3) if math.isfinite(dsg_eod) else "",
        })

    with (out_dir / "robustness_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("JEIC Robustness summary:")
    for s in summary:
        print(f"  {s['scenario']}: Surv={s['surv_f100']}/{s['surv_f101']}/{s['surv_f111']}%, NC-Acc={s['acc_f101']}/{s['acc_f111']}%, S_G={s['sg_f100']}->{s['sg_f101']}->{s['sg_f111']} (EOD d={s['delta_sg_eod']:+.3f})")


if __name__ == "__main__":
    main()

