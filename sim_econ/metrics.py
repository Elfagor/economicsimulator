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
        return float("nan")
    arr = np.maximum(0.0, arr)
    total = float(np.sum(arr))
    if total <= 1e-12:
        return float("nan")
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

    # Metriche rigorose di emergenza monetaria (accettazione come mezzo di scambio senza bisogno di consumo)
    mon_counts = np.zeros(n_items, dtype=float)
    first_half_counts = np.zeros(n_items, dtype=float)
    mon_acceptors_by_item = [set() for _ in range(n_items)]
    total_days = int(history.days[-1]) + 1 if n_steps > 0 else 0
    half_day = total_days // 2
    daily_mon_counts: Dict[int, np.ndarray] = {}
    for tr in history.trades:
        if tr.seller_satiated_on_payment and 0 <= tr.item_paid < n_items:
            mon_counts[tr.item_paid] += 1.0
            mon_acceptors_by_item[tr.item_paid].add(tr.seller_id)
            if tr.day < half_day:
                first_half_counts[tr.item_paid] += 1.0
            else:
                if tr.day not in daily_mon_counts:
                    daily_mon_counts[tr.day] = np.zeros(n_items, dtype=float)
                daily_mon_counts[tr.day][tr.item_paid] += 1.0
    mon_total = float(np.sum(mon_counts))
    mon_share = mon_total / max(1, len(history.trades))
    if mon_total > 0:
        shares = mon_counts / mon_total
        mon_hhi = float(np.sum(shares ** 2))
        best_mon_idx = int(np.argmax(mon_counts))
        mon_dom_good = history.item_names[best_mon_idx]
        mon_dom_share = float(shares[best_mon_idx])
        mon_accepting_agents_pct = 100.0 * len(mon_acceptors_by_item[best_mon_idx]) / max(1, n_agents)
        # Identify dominant good strictly from first half to avoid look-ahead bias
        if float(np.sum(first_half_counts)) > 0 and daily_mon_counts:
            first_half_dom_idx = int(np.argmax(first_half_counts))
            wins = sum(1 for arr in daily_mon_counts.values() if int(np.argmax(arr)) == first_half_dom_idx)
            mon_persistence_pct = 100.0 * wins / max(1, total_days - half_day)
        else:
            mon_persistence_pct = float("nan")
    else:
        mon_hhi = float("nan")
        mon_dom_good = None
        mon_dom_share = 0.0
        mon_accepting_agents_pct = 0.0
        mon_persistence_pct = float("nan")

    final_wealth = history.agent_wealth_value[-1] if n_steps > 0 else np.zeros(n_agents)
    final_alive_mask = history.alive_mask[-1] if n_steps > 0 else np.zeros(n_agents, dtype=bool)
    alive_wealth = final_wealth[final_alive_mask] if np.any(final_alive_mask) else np.zeros(1)
    all_wealth = np.where(final_alive_mask, final_wealth, 0.0) if n_steps > 0 else np.zeros(n_agents)

    return {
        "total_steps": n_steps,
        "num_agents_initial": n_agents,
        "num_agents_final": final_alive,
        "survival_rate": float(survival_rate),
        "total_deaths": len(history.deaths),
        "total_trades": len(history.trades),
        "indirect_resale_trades": indirect_trades,
        "crisis_trades": crisis_trades,
        "monetary_acceptance_trades": int(mon_total),
        "monetary_acceptance_share": float(mon_share),
        "monetary_hhi": float(mon_hhi),
        "monetary_dominant_good": mon_dom_good,
        "monetary_dominant_share": float(mon_dom_share),
        "monetary_accepting_agents_pct": float(mon_accepting_agents_pct),
        "monetary_persistence_pct": float(mon_persistence_pct),
        "total_reconversions": len(history.reconversions),
        "total_aid_gifts": int(history.total_aid_gifts),
        "total_redistributed_units": float(round(history.total_redistributed_units, 4)),
        "total_rebellions": int(history.total_rebellions),
        "total_expropriated_units": float(round(history.total_expropriated_units, 4)),
        "mean_stress": float(round(float(np.mean(history.mean_stress)), 4)) if history.mean_stress is not None and history.mean_stress.size else 0.0,
        "final_gini_wealth": compute_gini(alive_wealth),
        "final_gini_wealth_all": compute_gini(all_wealth),
        "mean_final_wealth_alive": float(np.mean(alive_wealth)),
        "mean_final_wealth_all": float(np.mean(all_wealth)),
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
