"""Reconcile CV in ejor_revision_raw.csv for runs with <=1 survivor using metrics.py (|V(t)|>=2)."""
from __future__ import annotations

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_control.controllers import run_ejor_trial
from sim_control.disturbances import SupplyShock


def _job(t):
    i, arch, s, topo, kw = t
    res = run_ejor_trial(
        architecture=arch,
        seed=s,
        num_agents=30,
        num_days=40,
        network_param_k=4,
        production_qty=6.5,
        disturbances=[SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)],
        shock_step=240,
        network_topology=topo,
        controller_kwargs=kw,
    )
    return i, res["mean_consensus_cv"]


def main() -> None:
    main_rows = list(csv.DictReader(open(ROOT / "outputs" / "ejor_study" / "ejor_main_raw.csv", encoding="utf-8")))
    rev_path = ROOT / "outputs" / "ejor_study" / "ejor_revision_raw.csv"
    rev = list(csv.DictReader(open(rev_path, encoding="utf-8")))
    fields = list(rev[0].keys())
    main_reac = {int(r["seed"]): r for r in main_rows if r["scenario"] == "Famine_Pulse_4d" and r["architecture"] == "decentralized_reactive"}
    for r in rev:
        if r["campaign"] == "ablation" and r["arm"] == "1_Reactive":
            r["mean_consensus_cv"] = main_reac[int(r["seed"])]["mean_consensus_cv"]
    todo = []
    for i, r in enumerate(rev):
        if float(r["survival_final_pct"]) <= 3.4 and not (r["campaign"] == "ablation" and r["arm"] == "1_Reactive"):
            kw = None
            if r["arm"] == "2_Healing_Only":
                kw = {"enable_healing": True, "enable_reconfig": False}
            elif r["arm"] == "5_Reconfig_Damped":
                kw = {"enable_healing": False, "enable_reconfig": True, "anti_herding": True, "switch_prob": 0.35, "cooldown_hours": 24}
            todo.append((i, r["architecture"], int(r["seed"]), r["network_topology"], kw))
    print(f"Recomputing {len(todo)} revision runs...", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=10) as ex:
            for i, cv in ex.map(_job, todo):
                rev[i]["mean_consensus_cv"] = f"{cv:.6f}" if not math.isnan(cv) else "nan"
    with open(rev_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rev)
    for camp, scen, arm in [
        ("ablation", "famine", "1_Reactive"),
        ("ablation", "famine", "2_Healing_Only"),
        ("ablation", "famine", "5_Reconfig_Damped"),
        ("sparse_central", "famine", "Centralized_Sparse"),
        ("er_topology", "famine", "ER_Reactive"),
    ]:
        cvs = [float(r["mean_consensus_cv"]) for r in rev if r["campaign"] == camp and r["scenario"] == scen and r["arm"] == arm and r["mean_consensus_cv"].lower() != "nan"]
        print(f"{camp} {arm}: CV={np.mean(cvs):.3f} (n={len(cvs)})")


if __name__ == "__main__":
    main()
