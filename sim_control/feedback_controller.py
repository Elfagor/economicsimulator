"""Distributed feedback controller (topology healing + urgency-driven reconversion) for EJOR."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np


class DistributedFeedbackController:
    """Strictly local feedback controller operating via 1-hop and 2-hop neighborhood state.

    Mechanisms:
      1. Local topology healing: if an alive node's alive degree drops below ``target_degree``,
         it queries an alive neighbor for a 2-hop alive contact (triadic closure).
      2. Urgency-feedback reconversion with hysteresis/cooldown: if a locally observed item
         exhibits critical deprivation urgency and low local stock while the agent's current
         item has comfortable local stock and low urgency, the agent switches production.
    """

    def __init__(
        self,
        target_degree: int = 4,
        urgency_trigger: float = 0.40,
        self_urgency_max: float = 0.15,
        min_local_surplus: float = 4.0,
        max_target_stock: float = 1.5,
        cooldown_hours: int = 24,
        switch_prob: float = 0.35,
        anti_herding: bool = True,
        same_type_only: bool = True,
        enable_healing: bool = True,
        enable_reconfig: bool = True,
    ) -> None:
        self.target_degree = int(target_degree)
        self.urgency_trigger = float(urgency_trigger)
        self.self_urgency_max = float(self_urgency_max)
        self.min_local_surplus = float(min_local_surplus)
        self.max_target_stock = float(max_target_stock)
        self.cooldown_hours = int(cooldown_hours)
        self.switch_prob = float(switch_prob)
        self.anti_herding = bool(anti_herding)
        self.same_type_only = bool(same_type_only)
        self.enable_healing = bool(enable_healing)
        self.enable_reconfig = bool(enable_reconfig)
        self._last_switch_step: Dict[int, int] = {}
        self.heal_count: int = 0
        self.switch_count: int = 0

    def __call__(self, step: int, engine: Any, agent_order: Optional[Sequence[int]] = None) -> None:
        alive_mask = np.array([st.alive for st in engine.states], dtype=bool)
        if not np.any(alive_mask):
            return

        net = engine.network
        cap = max(self.target_degree, 12, int(engine.config.network_param_k) * 3)
        ordered_states = [engine.states[aid] for aid in agent_order] if agent_order is not None else engine.states

        # 1. Local 2-hop topology healing (only if degree < target_degree)
        if self.enable_healing:
            for st in ordered_states:
                if not st.alive:
                    continue
                aid = st.spec.agent_id
                nbrs = net.get_neighbors(aid, alive_mask)
                if len(nbrs) >= self.target_degree or len(nbrs) >= cap:
                    continue
                # Query one alive neighbor for a 2-hop alive candidate
                nbr_set = set(nbrs)
                added = False
                for j in nbrs:
                    j_nbrs = net.get_neighbors(j, alive_mask)
                    for w in j_nbrs:
                        if w != aid and w not in nbr_set:
                            w_nbrs = net.get_neighbors(w, alive_mask)
                            if len(w_nbrs) < cap:
                                net.adjacency[aid, w] = True
                                net.adjacency[w, aid] = True
                                if w not in net._adj_lists[aid]:
                                    net._adj_lists[aid].append(w)
                                if aid not in net._adj_lists[w]:
                                    net._adj_lists[w].append(aid)
                                self.heal_count += 1
                                added = True
                                break
                    if added:
                        break

        # 2. Urgency-feedback local reconversion with cooldown hysteresis
        if not self.enable_reconfig:
            return
        num_items = engine.num_items
        items = engine.items
        allow_frac = bool(engine.config.allow_fractional_quantities)

        for st in ordered_states:
            if not st.alive or st.current_produced_item is None or st.current_production_qty <= 0.0:
                continue
            aid = st.spec.agent_id
            last_sw = self._last_switch_step.get(aid, -self.cooldown_hours)
            if (step - last_sw) < self.cooldown_hours:
                continue

            nbrs = net.get_neighbors(aid, alive_mask)
            local_group = [aid] + list(nbrs)

            loc_urg = np.zeros(num_items, dtype=float)
            loc_stock = np.zeros(num_items, dtype=float)
            for nid in local_group:
                nst = engine.states[nid]
                for iid in range(num_items):
                    loc_stock[iid] += float(nst.inventory[iid])
                    z = nst.spec.max_deprivation_hours.get(iid, float("inf"))
                    if np.isfinite(z) and z > 0.0:
                        u = float(nst.deprivation_hours[iid]) / float(z)
                        if u > loc_urg[iid]:
                            loc_urg[iid] = u

            curr = st.current_produced_item
            if loc_urg[curr] >= self.self_urgency_max or loc_stock[curr] < self.min_local_surplus:
                continue

            # Find most urgent item with low local stock (optionally with anti-herding check)
            local_prods = (
                {
                    engine.states[nid].current_produced_item
                    for nid in local_group
                    if engine.states[nid].alive and engine.states[nid].current_production_qty > 0.0
                }
                if self.anti_herding
                else set()
            )
            best_k = -1
            best_u = self.urgency_trigger
            for iid in range(num_items):
                if iid == curr or (self.anti_herding and iid in local_prods):
                    continue
                if self.same_type_only and items[iid].item_type != items[curr].item_type:
                    continue
                if loc_urg[iid] >= best_u and loc_stock[iid] <= self.max_target_stock:
                    best_u = loc_urg[iid]
                    best_k = iid

            if best_k >= 0 and engine.rng.random() <= self.switch_prob:
                old_val = items[curr].base_value
                new_val = max(1e-6, items[best_k].base_value)
                new_qty = st.current_production_qty * (old_val / new_val)
                if not allow_frac:
                    new_qty = float(max(1, int(round(new_qty))))
                else:
                    new_qty = max(0.5, round(new_qty, 2))
                st.current_produced_item = best_k
                st.current_production_qty = new_qty
                self._last_switch_step[aid] = step
                self.switch_count += 1


class CentralizedSparseController:
    """Global-information centralized production coordinator on a fixed sparse trading graph.

    Separates global state observability from complete-graph trading: reads global urgency and
    inventory across all alive agents to coordinate intra-domain switches without modifying
    the sparse trading topology.
    """

    def __init__(
        self,
        urgency_trigger: float = 0.40,
        self_urgency_max: float = 0.15,
        cooldown_hours: int = 24,
    ) -> None:
        self.urgency_trigger = float(urgency_trigger)
        self.self_urgency_max = float(self_urgency_max)
        self.cooldown_hours = int(cooldown_hours)
        self._last_switch_step: int = -cooldown_hours
        self.switch_count: int = 0

    def __call__(self, step: int, engine: Any) -> None:
        if (step - self._last_switch_step) < self.cooldown_hours:
            return
        alive_states = [st for st in engine.states if st.alive and st.current_produced_item is not None and st.current_production_qty > 0.0]
        if not alive_states:
            return

        num_items = engine.num_items
        items = engine.items
        allow_frac = bool(engine.config.allow_fractional_quantities)

        glob_urg = np.zeros(num_items, dtype=float)
        glob_stock = np.zeros(num_items, dtype=float)
        prod_counts = np.zeros(num_items, dtype=int)
        for st in engine.states:
            if not st.alive:
                continue
            if st.current_produced_item is not None and st.current_production_qty > 0.0:
                prod_counts[st.current_produced_item] += 1
            for iid in range(num_items):
                glob_stock[iid] += float(st.inventory[iid])
                z = st.spec.max_deprivation_hours.get(iid, float("inf"))
                if np.isfinite(z) and z > 0.0:
                    u = float(st.deprivation_hours[iid]) / float(z)
                    if u > glob_urg[iid]:
                        glob_urg[iid] = u

        # Find most globally urgent item
        best_k = int(np.argmax(glob_urg))
        if glob_urg[best_k] < self.urgency_trigger:
            return

        # Pick the producer with largest surplus in the same technological domain whose item is safe
        best_st = None
        best_surplus = -1.0
        for st in alive_states:
            curr = st.current_produced_item
            if curr == best_k or items[curr].item_type != items[best_k].item_type:
                continue
            if prod_counts[curr] <= 1 or glob_urg[curr] >= self.self_urgency_max:
                continue
            if glob_stock[curr] > best_surplus:
                best_surplus = glob_stock[curr]
                best_st = st

        if best_st is not None:
            curr = best_st.current_produced_item
            old_val = items[curr].base_value
            new_val = max(1e-6, items[best_k].base_value)
            new_qty = best_st.current_production_qty * (old_val / new_val)
            if not allow_frac:
                new_qty = float(max(1, int(round(new_qty))))
            else:
                new_qty = max(0.5, round(new_qty, 2))
            best_st.current_produced_item = best_k
            best_st.current_production_qty = new_qty
            self._last_switch_step = step
            self.switch_count += 1
