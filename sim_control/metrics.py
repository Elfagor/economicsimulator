"""Control-theoretic and resilience metrics for multi-agent resource networks."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np


class ControlStepTracker:
    """Post-step hook recording consensus error, viability margin, and communication load."""

    def __init__(self, total_steps: int) -> None:
        self.total_steps = int(total_steps)
        self.price_consensus_cv = np.full(total_steps, np.nan, dtype=float)
        self.max_deprivation_ratio = np.full(total_steps, np.nan, dtype=float)
        self.mean_deprivation_ratio = np.full(total_steps, np.nan, dtype=float)
        self.comm_messages = np.zeros(total_steps, dtype=int)

    def __call__(self, step: int, engine: Any, ref_prices: np.ndarray) -> None:
        alive = [st for st in engine.states if st.alive]
        if not alive:
            return

        # Spatial coefficient of variation of ask prices across alive agents (undefined for < 2 alive)
        if len(alive) >= 2:
            asks = np.array([st.ask_values for st in alive], dtype=float)
            means = np.mean(asks, axis=0)
            stds = np.std(asks, axis=0)
            valid = means > 1e-9
            if np.any(valid):
                self.price_consensus_cv[step] = float(np.mean(stds[valid] / means[valid]))

        # Normalized biological deprivation ratio (viability margin = 1 - max_ratio)
        ratios = []
        for st in alive:
            for iid, z in st.spec.max_deprivation_hours.items():
                if np.isfinite(z) and z > 0:
                    ratios.append(float(st.deprivation_hours[iid]) / float(z))
        if ratios:
            self.max_deprivation_ratio[step] = float(np.max(ratios))
            self.mean_deprivation_ratio[step] = float(np.mean(ratios))

        # Approximate per-step communication messages: O(N * c) local vs O(N^2) centralized
        n_alive = len(alive)
        if engine.config.central_market:
            self.comm_messages[step] = n_alive * max(1, n_alive - 1)
        else:
            c = max(1, int(engine.config.neighbors_contacted_per_hour))
            self.comm_messages[step] = n_alive * c


def compute_resilience_metrics(
    history: Any,
    tracker: ControlStepTracker,
    shock_step: Optional[int] = None,
    recovery_window: int = 24,
    recovery_threshold: float = 0.90,
    persistence_hours: int = 24,
) -> Dict[str, float]:
    """Compute summary viability, consensus, throughput, and recovery metrics."""
    n_agents = history.alive_mask.shape[1]
    total_steps = history.alive_count.shape[0]
    surv_final_pct = 100.0 * float(history.alive_count[-1]) / max(1, n_agents)
    mean_trades = float(np.mean(history.trades_per_step))

    valid_cv = tracker.price_consensus_cv[~np.isnan(tracker.price_consensus_cv)]
    mean_cv = float(np.mean(valid_cv)) if len(valid_cv) > 0 else float("nan")
    final_cv = float(valid_cv[-1]) if len(valid_cv) > 0 else float("nan")

    valid_depr = tracker.mean_deprivation_ratio[~np.isnan(tracker.mean_deprivation_ratio)]
    mean_viability_margin = 1.0 - float(np.mean(valid_depr)) if len(valid_depr) > 0 else 0.0
    total_comm_msgs = float(np.sum(tracker.comm_messages))

    recovery_time_h = float("nan")
    recovery_status = "no_shock"
    if shock_step is not None and 0 < shock_step < total_steps:
        recovery_status = "censored"
        pre_trades = float(np.mean(history.trades_per_step[max(0, shock_step - recovery_window):shock_step]))
        target = recovery_threshold * pre_trades
        if target > 0:
            max_t = total_steps - recovery_window + 1
            win_means = [float(np.mean(history.trades_per_step[t:t + recovery_window])) for t in range(shock_step, max_t)]
            saw_drop = False
            req_persist = max(1, int(persistence_hours))
            for idx, wm in enumerate(win_means):
                if not saw_drop:
                    if wm < target:
                        saw_drop = True
                elif wm >= target:
                    end_idx = idx + req_persist
                    if end_idx <= len(win_means) and all(w >= target for w in win_means[idx:end_idx]):
                        recovery_time_h = float(idx)
                        recovery_status = "observed"
                        break

    return {
        "survival_final_pct": surv_final_pct,
        "mean_trades_per_hour": mean_trades,
        "mean_consensus_cv": mean_cv,
        "final_consensus_cv": final_cv,
        "mean_viability_margin": mean_viability_margin,
        "total_comm_messages": total_comm_msgs,
        "recovery_time_hours": recovery_time_h,
        "recovery_status": recovery_status,
    }
