"""Esportazione completa della simulazione in formato CSV e JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

from ..config import SimulationConfig
from ..metrics import summarize_history
from ..models import SimulationHistory


def export_csv_json(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
) -> List[Path]:
    """Esporta configurazione, summary, serie temporali ed eventi in CSV/JSON."""
    out = Path(output_dir) / "data"
    out.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []

    exported.append(config.save_json(out / "config.json"))

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summarize_history(history), indent=2), encoding="utf-8")
    exported.append(summary_path)

    # Serie macro
    macro_path = out / "macro_timeseries.csv"
    with macro_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "day", "hour", "alive_count", "trades_per_step", "gini_wealth", "mean_stress", "rebellions_per_step"])
        for t in range(history.steps.size):
            st_val = float(history.mean_stress[t]) if history.mean_stress is not None else 0.0
            reb_val = int(history.rebellions_per_step[t]) if history.rebellions_per_step is not None else 0
            w.writerow([
                int(history.steps[t]),
                int(history.days[t]),
                int(history.hours[t]),
                int(history.alive_count[t]),
                int(history.trades_per_step[t]),
                round(float(history.gini_wealth[t]), 6),
                round(st_val, 6),
                reb_val,
            ])
    exported.append(macro_path)

    # Serie per bene/servizio (disponibili, accumulati, desiderio medio/max, prezzi, moneta-merce)
    items_path = out / "items_timeseries.csv"
    with items_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "step", "day", "hour", "item_id", "item_name", "item_type",
            "total_available", "total_accumulated", "mean_desire", "max_desire",
            "mean_price_index", "commodity_money_score", "active_producers",
        ])
        for t in range(history.steps.size):
            for i, nm in enumerate(history.item_names):
                w.writerow([
                    int(history.steps[t]),
                    int(history.days[t]),
                    int(history.hours[t]),
                    i,
                    nm,
                    history.item_types[i],
                    round(float(history.total_available_by_item[t, i]), 6),
                    round(float(history.total_accumulated_by_item[t, i]), 6),
                    round(float(history.mean_desire_by_item[t, i]), 6),
                    round(float(history.max_desire_by_item[t, i]), 6),
                    round(float(history.mean_price_index_by_item[t, i]), 6),
                    round(float(history.commodity_money_score[t, i]), 6),
                    int(history.active_producers_by_item[t, i]),
                ])
    exported.append(items_path)

    # Scambi
    trades_path = out / "trades.csv"
    with trades_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "step", "day", "hour", "buyer", "seller", "item_bought", "qty_bought",
            "item_paid", "qty_paid", "exchange_ratio", "buyer_crisis", "gouging_ratio", "is_indirect_resale",
        ])
        for tr in history.trades:
            w.writerow([
                tr.step, tr.day, tr.hour,
                history.agent_names[tr.buyer_id],
                history.agent_names[tr.seller_id],
                history.item_names[tr.item_bought],
                round(tr.qty_bought, 6),
                history.item_names[tr.item_paid],
                round(tr.qty_paid, 6),
                round(tr.exchange_ratio, 6),
                int(tr.buyer_crisis),
                round(tr.gouging_ratio, 6),
                int(tr.is_indirect_resale),
            ])
    exported.append(trades_path)

    return exported
