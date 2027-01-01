"""Exogenous disturbances and structural faults for multi-agent resilience testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


@dataclass
class SupplyShock:
    """Multiplicative step or pulse perturbation on production capacity.

    ``factor < 1.0`` models a scarcity/famine shock; ``factor > 1.0`` models a
    technological productivity upgrade. If ``end_step`` is None, the shock
    persists until the end of the simulation.

    The shock acts exclusively on ``st.production_shock_factor`` so that
    ``st.current_production_qty`` always preserves the unperturbed nominal
    productive capacity across reconversions.
    """

    start_step: int
    item_ids: Sequence[int]
    factor: float
    end_step: Optional[int] = None
    _applied: bool = False
    _restored: bool = False
    _applied_factors: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.factor <= 0.0:
            raise ValueError(f"SupplyShock factor must be strictly positive, got {self.factor}")

    def apply_if_due(self, step: int, engine: Any) -> None:
        target_set = set(self.item_ids)
        in_window = step >= self.start_step and (self.end_step is None or step < self.end_step)

        if in_window:
            for st in engine.states:
                aid = st.spec.agent_id
                if st.current_produced_item in target_set:
                    if aid not in self._applied_factors:
                        st.production_shock_factor = max(0.0, float(st.production_shock_factor) * self.factor)
                        self._applied_factors[aid] = self.factor
                elif aid in self._applied_factors:
                    old_f = self._applied_factors.pop(aid)
                    if old_f > 0.0:
                        st.production_shock_factor = max(0.0, float(st.production_shock_factor) / old_f)
            self._applied = True

        if self.end_step is not None and self._applied and not self._restored and step >= self.end_step:
            for st in engine.states:
                aid = st.spec.agent_id
                if aid in self._applied_factors:
                    old_f = self._applied_factors.pop(aid)
                    if old_f > 0.0:
                        st.production_shock_factor = max(0.0, float(st.production_shock_factor) / old_f)
            self._restored = True


@dataclass
class LinkFailure:
    """Permanent removal of a fraction of undirected network edges at ``trigger_step``."""

    trigger_step: int
    drop_fraction: float
    rng_seed: int = 0
    _applied: bool = False
    removed_edges: int = 0

    def apply_if_due(self, step: int, engine: Any) -> None:
        if self._applied or step < self.trigger_step:
            return
        self._applied = True
        if self.drop_fraction <= 0.0:
            return
        edges: List[tuple[int, int]] = []
        adj = engine.network._adj_lists
        adj_mat = engine.network.adjacency
        for u, nbrs in enumerate(adj):
            for v in nbrs:
                if u < v:
                    edges.append((u, v))
        if not edges:
            return
        rng = np.random.default_rng(self.rng_seed)
        n_drop = min(len(edges), max(1, int(round(len(edges) * self.drop_fraction))))
        idx = rng.choice(len(edges), size=n_drop, replace=False)
        for i in idx:
            u, v = edges[int(i)]
            if v in adj[u]:
                adj[u].remove(v)
            if u in adj[v]:
                adj[v].remove(u)
            adj_mat[u, v] = False
            adj_mat[v, u] = False
            # Also prune dropped edges from referral memory
            for key, sups in engine.network.known_suppliers.items():
                aid, _ = key
                if aid == u and v in sups:
                    sups.remove(v)
                elif aid == v and u in sups:
                    sups.remove(u)
            self.removed_edges += 1


@dataclass
class NodeOutage:
    """Disables production (or removes agents) for a random fraction of alive nodes."""

    trigger_step: int
    fraction: float
    rng_seed: int = 0
    kill_nodes: bool = False
    _applied: bool = False
    affected_nodes: int = 0

    def apply_if_due(self, step: int, engine: Any) -> None:
        if self._applied or step < self.trigger_step:
            return
        self._applied = True
        if self.fraction <= 0.0:
            return
        alive_states = [st for st in engine.states if st.alive]
        if not alive_states:
            return
        rng = np.random.default_rng(self.rng_seed)
        n_aff = min(len(alive_states), max(1, int(round(len(alive_states) * self.fraction))))
        idx = rng.choice(len(alive_states), size=n_aff, replace=False)
        for i in idx:
            st = alive_states[int(i)]
            if self.kill_nodes:
                st.alive = False
                st.inventory[:] = 0.0
                st.item_batches.clear()
                st.desire_levels[:] = 0.0
            else:
                st.current_production_qty = 0.0
                st.reconversion_target = None
                st.reconversion_remaining_hours = 0
            self.affected_nodes += 1


class DisturbanceSchedule:
    """Composite pre-step hook applying a sequence of exogenous disturbances."""

    def __init__(self, disturbances: Sequence[Any]) -> None:
        self.disturbances = list(disturbances)

    def __call__(self, step: int, engine: Any) -> None:
        for d in self.disturbances:
            d.apply_if_due(step, engine)
