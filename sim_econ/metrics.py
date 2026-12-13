"""Metriche economiche aggregate, disuguaglianza (Gini), moneta-merce e analisi collassi."""

from __future__ import annotations

from typing import Any, Dict
import numpy as np

from .models import SimulationHistory


def compute_gini(values: np.ndarray) -> float:
    """Calcola il coefficiente di Gini per un vettore non negativo."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    arr = np.maximum(0.0, arr)
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * sorted_arr)) / (n * total) - (n + 1.0) / n)


def summarize_history(history: SimulationHistory) -> Dict[str, Any]:
    """Produce un dizionario di statistiche riassuntive della simulazione."""
    n_steps = int(history.steps.size)
    n_agents = len(history.agent_names)
    n_items = len(history.item_names)

    final_alive = int(history.alive_count[-1]) if n_steps > 0 else 0
    survival_rate = final_alive / max(1, n_agents)

    # Identifica l'eventuale moneta-merce emergente (bene con punteggio medio finale piu alto)
    goods_indices = [i for i, t in enumerate(history.item_types) if t == "good"]
    emergent_money = None
    emergent_money_score = 0.0
    if goods_indices and n_steps > 0:
        tail = max(1, n_steps // 5)
        mean_tail_scores = np.mean(history.commodity_money_score[-tail:, :], axis=0)
        best_g = max(goods_indices, key=lambda idx: float(mean_tail_scores[idx]))
        emergent_money_score = float(mean_tail_scores[best_g])
        if emergent_money_score > 0.05:
            emergent_money = history.item_names[best_g]

    indirect_trades = sum(1 for tr in history.trades if tr.is_indirect_resale)
    crisis_trades = sum(1 for tr in history.trades if tr.buyer_crisis)

    final_wealth = history.agent_wealth_value[-1] if n_steps > 0 else np.zeros(n_agents)
    final_alive_mask = history.alive_mask[-1] if n_steps > 0 else np.zeros(n_agents, dtype=bool)
    alive_wealth = final_wealth[final_alive_mask] if np.any(final_alive_mask) else np.zeros(1)

    return {
        "total_steps": n_steps,
        "num_agents_initial": n_agents,
        "num_agents_final": final_alive,
        "survival_rate": float(survival_rate),
        "total_deaths": len(history.deaths),
        "total_trades": len(history.trades),
        "indirect_resale_trades": indirect_trades,
        "crisis_trades": crisis_trades,
        "total_reconversions": len(history.reconversions),
        "total_aid_gifts": int(history.total_aid_gifts),
        "total_redistributed_units": float(round(history.total_redistributed_units, 4)),
        "total_rebellions": int(history.total_rebellions),
        "total_expropriated_units": float(round(history.total_expropriated_units, 4)),
        "mean_stress": float(round(float(np.mean(history.mean_stress)), 4)) if history.mean_stress is not None and history.mean_stress.size else 0.0,
        "final_gini_wealth": compute_gini(alive_wealth),
        "mean_final_wealth_alive": float(np.mean(alive_wealth)),
        "emergent_commodity_money": emergent_money,
        "emergent_commodity_money_score": emergent_money_score,
        "num_items": n_items,
        "final_total_available_by_item": {
            history.item_names[i]: float(history.total_available_by_item[-1, i]) for i in range(n_items)
        }
        if n_steps > 0
        else {},
        "final_total_accumulated_by_item": {
            history.item_names[i]: float(history.total_accumulated_by_item[-1, i]) for i in range(n_items)
        }
        if n_steps > 0
        else {},
    }
