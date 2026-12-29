"""Update ejor_main_raw.csv with same_type_only=True feedback runs (150 runs)
and run the EJOR scalability suite N in {30, 60, 120, 200} (120 runs).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from run_ejor_experiments import ARCHITECTURES, SCENARIOS, _run_main_one, _run_scale_one


def main() -> None:
    out_dir = Path("outputs/ejor_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    # 1. Re-run decentralized_feedback with same_type_only=True (150 runs) and merge into ejor_main_raw.csv
    main_path = out_dir / "ejor_main_raw.csv"
    existing = [r for r in csv.DictReader(open(main_path, encoding="utf-8")) if r["architecture"] != "decentralized_feedback"]
    seeds_main = list(range(100, 130))
    tasks_fb = [(sc, "decentralized_feedback", s) for sc in SCENARIOS for s in seeds_main]
    print(f"Updating decentralized_feedback ({len(tasks_fb)} runs, same_type_only=True)...", flush=True)

    fb_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_run_main_one, t) for t in tasks_fb]):
            fb_res.append(f.result())

    # Convert existing numeric fields for uniform sorting
    merged: List[Dict[str, Any]] = []
    for r in existing:
        r2 = dict(r)
        r2["seed"] = int(r2["seed"])
        merged.append(r2)
    merged.extend(fb_res)
    merged.sort(key=lambda r: (SCENARIOS.index(r["scenario"]), ARCHITECTURES.index(r["architecture"]), int(r["seed"])))

    fields_main = [
        "scenario", "architecture", "seed", "num_agents", "num_days",
        "survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv",
        "final_consensus_cv", "mean_viability_margin", "recovery_time_hours",
        "total_comm_messages", "elapsed_s",
    ]
    with open(main_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields_main)
        w.writeheader()
        for r in merged:
            w.writerow({k: r.get(k, "") for k in fields_main})
    print(f"Updated {main_path} ({len(merged)} rows)", flush=True)

    # 2. Scalability sweep N in {30, 60, 120, 200} x 3 archs x 10 seeds = 120 runs
    scale_archs = ("decentralized_reactive", "decentralized_feedback", "centralized_benchmark")
    scale_ns = (30, 60, 120, 200)
    seeds_scale = list(range(200, 210))
    tasks_scale = [(n_ag, arch, s) for n_ag in scale_ns for arch in scale_archs for s in seeds_scale]
    print(f"Running EJOR scalability sweep ({len(tasks_scale)} runs)...", flush=True)

    scale_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_run_scale_one, t) for t in tasks_scale]):
            scale_res.append(f.result())

    scale_res.sort(key=lambda r: (int(r["num_agents"]), scale_archs.index(r["architecture"]), int(r["seed"])))
    fields_scale = [
        "num_agents", "architecture", "seed", "survival_final_pct",
        "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin",
        "total_comm_messages", "elapsed_s",
    ]
    scale_path = out_dir / "ejor_scalability_raw.csv"
    with open(scale_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields_scale)
        w.writeheader()
        for r in scale_res:
            w.writerow({k: r.get(k, "") for k in fields_scale})
    print(f"Saved {scale_path} ({len(scale_res)} rows)", flush=True)


if __name__ == "__main__":
    main()
