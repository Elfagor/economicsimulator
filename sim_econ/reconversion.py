"""Riconversione produttiva e rilevazione della fragilita su grafo di dipendenze."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence
import numpy as np

from .config import SimulationConfig
from .models import AgentState, AgentStrategy, ItemSpec, ItemType, ReconversionEvent
from .network import SocialNetwork


def count_active_producers(states: Sequence[AgentState], num_items: int) -> np.ndarray:
    """Conta quanti agenti vivi hanno capacita produttiva positiva per ciascun item."""
    counts = np.zeros(num_items, dtype=int)
    for st in states:
        if st.alive and st.current_produced_item is not None and st.current_production_qty > 0.0:
            counts[st.current_produced_item] += 1
    return counts


def step_reconversion(
    step: int,
    states: Sequence[AgentState],
    items: Sequence[ItemSpec],
    network: SocialNetwork,
    config: SimulationConfig,
) -> List[ReconversionEvent]:
    """Gestisce l'apprendimento di nuove produzioni quando un bene diventa critico o molto richiesto."""
    events: List[ReconversionEvent] = []
    if not config.enable_reconversion or len(items) <= 1:
        return events

    num_items = len(items)
    alive_mask = np.array([st.alive for st in states], dtype=bool)
    producer_counts = count_active_producers(states, num_items)

    # Avanza eventuali riconversioni in corso
    for st in states:
        if not st.alive or st.reconversion_target is None:
            continue
        st.reconversion_remaining_hours -= 1
        if st.reconversion_remaining_hours <= 0:
            if st.current_production_qty <= 0.0:
                # An agent whose capacity was permanently disabled (e.g. NodeOutage) cannot recover via reconversion
                st.reconversion_target = None
                st.reconversion_remaining_hours = 0
                continue
            old_item = st.current_produced_item
            new_item = st.reconversion_target
            old_qty = st.current_production_qty
            old_val = items[old_item].base_value if old_item is not None else 1.0
            new_val = max(1e-6, items[new_item].base_value)
            # Conserva approssimativamente il valore giornaliero di output scalato dalla difficolta
            if old_qty <= 0:
                old_qty = 4.0
            st.current_produced_item = new_item
            st.current_production_qty = max(
                1.0 if not config.allow_fractional_quantities else 0.5,
                round(old_qty * (old_val / new_val), 2),
            )
            if not config.allow_fractional_quantities:
                st.current_production_qty = float(max(1, int(round(st.current_production_qty))))
            st.reconversion_target = None
            st.reconversion_remaining_hours = 0
            events.append(
                ReconversionEvent(step=step, agent_id=st.spec.agent_id, old_item=old_item, new_item=new_item)
            )

    # Valuta nuove decisioni di riconversione solo dopo una fase iniziale di assestamento (giorno 1+) e 1 volta al giorno
    if step < config.hours_per_day or step % config.hours_per_day != 0:
        return events

    # Calcola fabbisogno vivo e offerta giornaliera stimata per evitare fughe di massa da beni essenziali
    alive_count = int(np.sum(alive_mask))
    daily_demand = np.zeros(num_items, dtype=float)
    daily_supply = np.zeros(num_items, dtype=float)
    for st in states:
        if not st.alive:
            continue
        for iid, req_q in st.spec.consumption_qty.items():
            per_h = max(1, st.spec.consumption_period_hours.get(iid, config.hours_per_day))
            daily_demand[iid] += req_q * (config.hours_per_day / per_h)
        if st.current_produced_item is not None and st.reconversion_target is None:
            p_int = max(1, st.spec.production_interval_hours)
            daily_supply[st.current_produced_item] += (
                st.current_production_qty * st.production_shock_factor * (config.hours_per_day / p_int)
            )

    max_switches_today = max(1, alive_count // 12)
    switches_started = 0

    for st in states:
        if switches_started >= max_switches_today:
            break
        if not st.alive or st.reconversion_target is not None:
            continue
        # Escludi produttori disabilitati permanentemente (es. NodeOutage con capacita nulla)
        if st.current_produced_item is not None and st.current_production_qty <= 0.0:
            continue
        # Gli intermediari puri non producono a meno che non siano costretti da scarsita estrema
        if st.spec.strategy == AgentStrategy.INTERMEDIARY and st.current_produced_item is None:
            continue

        neighbors = network.get_neighbors(st.spec.agent_id, alive_mask)
        if not neighbors:
            continue

        # Osserva domanda, prezzi offerti e stato di salute dei produttori nei vicini
        obs_bids = np.mean([states[n_id].bid_values for n_id in neighbors], axis=0)
        obs_desire = np.mean([states[n_id].desire_levels for n_id in neighbors], axis=0)

        # Rileva se qualche produttore di un item sta per morire (privazione >= 60% di z)
        dying_producer_by_item = np.zeros(num_items, dtype=bool)
        if config.reconversion_on_dying_producer:
            for n_id in neighbors:
                nst = states[n_id]
                p_it = nst.current_produced_item
                if p_it is not None:
                    for req_k, z_val in nst.spec.max_deprivation_hours.items():
                        if math.isfinite(z_val) and z_val > 0 and (nst.deprivation_hours[req_k] / z_val) >= 0.60:
                            dying_producer_by_item[p_it] = True
                            break

        cur_id: Optional[int] = st.current_produced_item
        if cur_id is not None:
            cur_score = float(obs_bids[cur_id] * (1.0 + 0.3 * obs_desire[cur_id]))
            # Non abbandonare un bene essenziale se la sua offerta copre a stento o meno la domanda
            if items[cur_id].essential:
                if producer_counts[cur_id] <= 1:
                    continue
                my_out = (
                    st.current_production_qty
                    * st.production_shock_factor
                    * (config.hours_per_day / max(1, st.spec.production_interval_hours))
                )
                if daily_supply[cur_id] - my_out < daily_demand[cur_id] * 1.10:
                    continue
        else:
            cur_score = 1.0

        best_item: Optional[int] = None
        best_score = cur_score
        trigger = config.reconversion_price_trigger / max(0.2, st.spec.reconversion_sensitivity)

        for it in items:
            iid = it.item_id
            if iid == cur_id:
                continue
            if it.item_type == ItemType.SERVICE and not config.reconversion_allow_services:
                continue
            # Non abbandonare mai un bene essenziale per uno non essenziale
            if cur_id is not None and items[cur_id].essential and not it.essential:
                continue
            # Riconverti solo verso beni/servizi che hanno effettivamente deficit o produttori in difficolta
            if daily_supply[iid] >= daily_demand[iid] * 1.25 and not dying_producer_by_item[iid]:
                continue

            if it.essential and producer_counts[iid] == 0:
                scarcity_bonus = 4.0
            elif it.essential and (dying_producer_by_item[iid] or daily_supply[iid] < daily_demand[iid]):
                scarcity_bonus = 2.5
            elif dying_producer_by_item[iid]:
                scarcity_bonus = 1.75
            else:
                scarcity_bonus = 1.0
            cand_score = float(obs_bids[iid] * (1.0 + 0.5 * obs_desire[iid]) * scarcity_bonus)
            if cand_score > best_score * trigger:
                best_score = cand_score
                best_item = iid

        if best_item is not None:
            delay = max(1, int(round(config.reconversion_base_hours * items[best_item].reconversion_difficulty)))
            st.reconversion_target = best_item
            st.reconversion_remaining_hours = delay
            switches_started += 1
            if cur_id is not None:
                producer_counts[cur_id] = max(0, producer_counts[cur_id] - 1)
                my_out = (
                    st.current_production_qty
                    * st.production_shock_factor
                    * (config.hours_per_day / max(1, st.spec.production_interval_hours))
                )
                daily_supply[cur_id] = max(0.0, daily_supply[cur_id] - my_out)
            producer_counts[best_item] += 1

    return events
