"""Apprendimento ed evoluzione delle strategie degli agenti (Algoritmi Genetici / Evolutivi e RL)."""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np

from .config import SimulationConfig
from .models import AgentState, AgentStrategy, ItemSpec
from .network import SocialNetwork

_ALL_STRATEGIES = (AgentStrategy.PRODUCER, AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY)


def compute_agent_wealth(
    state: AgentState,
    ref_prices: np.ndarray,
) -> float:
    """Calcola la ricchezza stimata dell'agente ai prezzi medi correnti."""
    if not state.alive:
        return 0.0
    return float(np.dot(state.inventory, ref_prices))


def _apply_strategy_production_rule(st: AgentState, states: Sequence[AgentState]) -> None:
    """Adatta il volume produttivo se l'agente diventa/smette di essere Intermediario."""
    if st.spec.strategy == AgentStrategy.INTERMEDIARY and st.current_produced_item is not None:
        same_prod = sum(
            1 for other in states if other.alive and other.current_produced_item == st.current_produced_item
        )
        if same_prod > 1:
            st.current_production_qty = max(0.0, round(st.current_production_qty * 0.25, 2))
    elif st.spec.strategy != AgentStrategy.INTERMEDIARY and st.current_production_qty < st.spec.production_qty:
        st.current_production_qty = st.spec.production_qty


def step_evolutionary_learning(
    day: int,
    states: Sequence[AgentState],
    items: Sequence[ItemSpec],
    ref_prices: np.ndarray,
    network: SocialNetwork,
    config: SimulationConfig,
    rng: np.random.Generator,
    rl_q_tables: Dict[int, Dict[AgentStrategy, float]] | None = None,
    prev_fitness: np.ndarray | None = None,
) -> None:
    """Aggiorna strategie tramite apprendimento evolutivo/genetico o RL individuale."""
    if not config.enable_learning:
        return
    interval = max(1, config.learning_interval_days)
    if day <= 0 or day % interval != 0:
        return

    alive_mask = np.array([st.alive for st in states], dtype=bool)
    wealth = np.array([compute_agent_wealth(st, ref_prices) for st in states], dtype=float)
    fitness = np.array([wealth[st.spec.agent_id] + 0.5 * st.cumulative_utility for st in states], dtype=float)

    if config.learning_mode == "rl" and rl_q_tables is not None:
        lr = 0.35
        eps = 0.15
        for st in states:
            if not st.alive:
                continue
            aid = st.spec.agent_id
            q_map = rl_q_tables.setdefault(aid, {s: 0.0 for s in _ALL_STRATEGIES})
            reward = fitness[aid] - (float(prev_fitness[aid]) if prev_fitness is not None else 0.0)
            cur_s = st.spec.strategy
            q_map[cur_s] = (1.0 - lr) * q_map[cur_s] + lr * reward

            if rng.random() < eps:
                new_s = _ALL_STRATEGIES[int(rng.integers(0, len(_ALL_STRATEGIES)))]
            else:
                new_s = max(_ALL_STRATEGIES, key=lambda s: q_map[s])

            if new_s != cur_s:
                st.spec.strategy = new_s
                if new_s == AgentStrategy.PRODUCER:
                    st.spec.hoarding_target_days = min(st.spec.hoarding_target_days, 1.0)
                    st.spec.markup_aggression = min(st.spec.markup_aggression, 0.3)
                elif new_s == AgentStrategy.HOARDER:
                    st.spec.hoarding_target_days = max(st.spec.hoarding_target_days, 2.5)
                    st.spec.markup_aggression = max(st.spec.markup_aggression, 0.8)
                else:
                    st.spec.hoarding_target_days = max(st.spec.hoarding_target_days, 2.0)
                    st.spec.markup_aggression = max(st.spec.markup_aggression, 1.0)
                _apply_strategy_production_rule(st, states)

        if prev_fitness is not None:
            prev_fitness[:] = fitness
        return

    # Modalita evolutiva / genetica: imitazione con crossover e mutazione
    old_specs = [
        (
            st.spec.strategy,
            st.spec.hoarding_target_days,
            st.spec.markup_aggression,
            st.spec.reconversion_sensitivity,
        )
        for st in states
    ]

    for st in states:
        if not st.alive:
            continue
        neighbors = network.get_neighbors(st.spec.agent_id, alive_mask)
        if not neighbors:
            continue

        my_fitness = fitness[st.spec.agent_id]
        best_n = max(neighbors, key=lambda n_id: fitness[n_id])
        best_fitness = fitness[best_n]

        if best_fitness > my_fitness * 1.10 and rng.random() < config.learning_imitation_prob:
            strat, hoard, markup, reconv = old_specs[best_n]
            st.spec.strategy = strat
            # Crossover genetico (media pesata verso il genitore piu adatto)
            st.spec.hoarding_target_days = 0.35 * st.spec.hoarding_target_days + 0.65 * hoard
            st.spec.markup_aggression = 0.35 * st.spec.markup_aggression + 0.65 * markup
            st.spec.reconversion_sensitivity = 0.35 * st.spec.reconversion_sensitivity + 0.65 * reconv
            _apply_strategy_production_rule(st, states)

        if config.learning_mutation_std > 0:
            std = config.learning_mutation_std
            st.spec.hoarding_target_days = float(
                np.clip(st.spec.hoarding_target_days + rng.normal(0.0, std), 0.0, 10.0)
            )
            st.spec.markup_aggression = float(
                np.clip(st.spec.markup_aggression + rng.normal(0.0, std * 0.5), 0.0, 2.5)
            )
            st.spec.reconversion_sensitivity = float(
                np.clip(st.spec.reconversion_sensitivity + rng.normal(0.0, std * 0.5), 0.2, 3.0)
            )
