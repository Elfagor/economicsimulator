"""Re-run all 150 Node_Outage_40 (Capacity Outage) trials with the final NodeOutage/anti-herding code."""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_ejor_experiments import ARCHITECTURES, _run_main_one

OUT_DIR = ROOT / "outputs" / "ejor_study"


def main() -> None:
    tasks = [("Node_Outage_40", arch, seed) for arch in ARCHITECTURES for seed in range(100, 130)]
    print(f"Running {len(tasks)} Node_Outage_40 trials...", flush=True)
    t0 = time.perf_counter()
    results: Dict[Tuple[str, int], Dict[str, Any]] = {}
    max_workers = max(1, min(10, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_run_main_one, tasks):
            results[(res["architecture"], int(res["seed"]))] = res

    main_csv = OUT_DIR / "ejor_main_raw.csv"
    rows = list(csv.DictReader(open(main_csv, encoding="utf-8")))
    fields = list(rows[0].keys())
    if "recovery_status" not in fields:
        fields.append("recovery_status")

    updated = 0
    for r in rows:
        if r["scenario"] == "Node_Outage_40":
            res = results[(r["architecture"], int(r["seed"]))]
            for k in (
                "survival_final_pct",
                "mean_trades_per_hour",
                "mean_consensus_cv",
                "final_consensus_cv",
                "mean_viability_margin",
                "recovery_time_hours",
                "total_comm_messages",
                "elapsed_s",
            ):
                v = res[k]
                r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
            r["recovery_status"] = str(res["recovery_status"])
            updated += 1

    assert updated == 150, f"Expected 150 updated rows, got {updated}"
    with open(main_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Updated {updated} Node_Outage_40 rows in {main_csv} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
