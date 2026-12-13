"""Rete sociale locale, propagazione dell'informazione (referral) e memoria reputazionale."""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np

from .config import SimulationConfig
from .models import AgentState


class SocialNetwork:
    """Gestisce la topologia locale, i contatti appresi per passaparola e la fiducia bilaterale."""

    def __init__(self, num_agents: int, config: SimulationConfig, rng: np.random.Generator) -> None:
        self.n = num_agents
        self.config = config
        self.rng = rng
        self.adjacency = self._build_topology(num_agents, config, rng)
        self._adj_lists: List[List[int]] = [
            [int(j) for j in np.flatnonzero(self.adjacency[i])] for i in range(num_agents)
        ]
        self.trust = np.ones((num_agents, num_agents), dtype=float)
        np.fill_diagonal(self.trust, 1.0)
        # Memoria dei fornitori consigliati per ciascun agente e item: (agent_id, item_id) -> set di seller_id
        self.known_suppliers: Dict[tuple[int, int], List[int]] = {}

    @staticmethod
    def _build_topology(n: int, config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
        adj = np.zeros((n, n), dtype=bool)
        if n <= 1:
            return adj

        topo = config.network_topology.lower()
        if config.central_market or topo == "complete" or n <= 4:
            adj[:, :] = True
            np.fill_diagonal(adj, False)
            return adj

        k = max(2, min(n - 1, config.network_param_k))
        p = float(np.clip(config.network_param_p, 0.0, 1.0))

        if topo == "ring":
            half = max(1, k // 2)
            for i in range(n):
                for d in range(1, half + 1):
                    j1 = (i + d) % n
                    j2 = (i - d) % n
                    adj[i, j1] = adj[j1, i] = True
                    adj[i, j2] = adj[j2, i] = True
        elif topo == "watts_strogatz":
            half = max(1, k // 2)
            for i in range(n):
                for d in range(1, half + 1):
                    j = (i + d) % n
                    adj[i, j] = adj[j, i] = True
            for i in range(n):
                for d in range(1, half + 1):
                    if rng.random() < p:
                        old_j = (i + d) % n
                        candidates = [c for c in range(n) if c != i and not adj[i, c]]
                        if candidates:
                            new_j = int(rng.choice(candidates))
                            adj[i, old_j] = adj[old_j, i] = False
                            adj[i, new_j] = adj[new_j, i] = True
        elif topo == "erdos_renyi":
            prob = p if p > 0 else min(1.0, k / max(1, n - 1))
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < prob:
                        adj[i, j] = adj[j, i] = True
            # Garantisce assenza di nodi isolati
            for i in range(n):
                if not np.any(adj[i]):
                    j = int(rng.integers(0, n - 1))
                    if j >= i:
                        j += 1
                    adj[i, j] = adj[j, i] = True
        elif topo == "barabasi_albert":
            m = max(1, min(n - 1, k // 2 if k >= 2 else 1))
            init = m + 1
            for i in range(init):
                for j in range(i + 1, init):
                    adj[i, j] = adj[j, i] = True
            for new_node in range(init, n):
                degrees = adj[:new_node, :new_node].sum(axis=1).astype(float) + 1.0
                probs = degrees / degrees.sum()
                targets = rng.choice(np.arange(new_node), size=min(m, new_node), replace=False, p=probs)
                for t in targets:
                    adj[new_node, int(t)] = adj[int(t), new_node] = True
        else:
            adj[:, :] = True
            np.fill_diagonal(adj, False)

        return adj

    def get_neighbors(self, agent_id: int, alive_mask: np.ndarray) -> List[int]:
        """Restituisce tutti i vicini vivi (diretti o di mercato centrale)."""
        if self.config.central_market:
            return [j for j in range(self.n) if j != agent_id and alive_mask[j]]
        return [j for j in self._adj_lists[agent_id] if alive_mask[j]]

    def select_contacts_for_item(
        self,
        agent_id: int,
        item_id: int,
        alive_mask: np.ndarray,
        in_crisis: bool,
    ) -> List[int]:
        """Seleziona fino a k vicini (piu eventuali referral appresi), applicando eventuale boicottaggio in tempo di pace."""
        neighbors = self.get_neighbors(agent_id, alive_mask)
        referrals = [j for j in self.known_suppliers.get((agent_id, item_id), []) if j != agent_id and alive_mask[j]]

        pool: List[int] = []
        seen = set()
        for j in referrals + neighbors:
            if j not in seen:
                seen.add(j)
                pool.append(j)

        if not pool:
            return []

        # In tempo di pace, filtra/penalizza venditori boicottati per scarsa reputazione
        if self.config.enable_reputation and not self.config.central_market and not in_crisis:
            trusted = [j for j in pool if self.trust[agent_id, j] >= self.config.boycott_trust_threshold]
            if trusted:
                pool = trusted

        if self.config.central_market:
            self.rng.shuffle(pool)
            return pool

        # Priorita ai referral recenti piu un campione casuale di k vicini
        limit = max(1, self.config.neighbors_contacted_per_hour)
        if len(pool) <= limit:
            self.rng.shuffle(pool)
            return pool

        ref_set = set(referrals)
        ref_kept = [j for j in pool if j in ref_set][:limit]
        remaining = [j for j in pool if j not in ref_kept]
        self.rng.shuffle(remaining)
        needed = max(0, limit - len(ref_kept))
        return ref_kept + remaining[:needed]

    def ask_referrals(
        self,
        asker_id: int,
        neighbor_id: int,
        item_id: int,
        states: Sequence[AgentState],
    ) -> None:
        """Passaparola: il vicino suggerisce chi tra i suoi contatti produce o possiede il bene cercato."""
        if not self.config.enable_referrals or self.config.central_market:
            return
        candidates: List[int] = []
        for k_id in self._adj_lists[neighbor_id]:
            if k_id == asker_id:
                continue
            st = states[k_id]
            if not st.alive:
                continue
            if st.current_produced_item == item_id or st.inventory[item_id] > 0.5:
                candidates.append(k_id)

        if not candidates:
            return
        self.rng.shuffle(candidates)
        picked = candidates[: self.config.referral_max_links_per_query]
        key = (asker_id, item_id)
        existing = self.known_suppliers.setdefault(key, [])
        max_degree = max(12, self.config.network_param_k * 3)
        for c in picked:
            if c not in existing and len(existing) < 6:
                existing.append(c)
            # Rafforza la rete sociale appresa fino a un limite realistico di vicinato
            if (
                not self.adjacency[asker_id, c]
                and len(self._adj_lists[asker_id]) < max_degree
                and len(self._adj_lists[c]) < max_degree
            ):
                self.adjacency[asker_id, c] = True
                self.adjacency[c, asker_id] = True
                self._adj_lists[asker_id].append(c)
                self._adj_lists[c].append(asker_id)

    def record_trade_reputation(
        self,
        buyer_id: int,
        seller_id: int,
        buyer_crisis: bool,
        gouging_ratio: float,
    ) -> None:
        """Aggiorna la memoria relazionale dopo uno scambio."""
        if not self.config.enable_reputation:
            return
        if buyer_crisis and gouging_ratio >= self.config.gouging_threshold_ratio:
            self.trust[buyer_id, seller_id] = max(
                0.0, self.trust[buyer_id, seller_id] - self.config.reputation_penalty
            )
        elif gouging_ratio <= 1.15:
            self.trust[buyer_id, seller_id] = min(1.0, self.trust[buyer_id, seller_id] + 0.03)

    def daily_recovery(self) -> None:
        """Lento recupero di fiducia nel tempo."""
        if not self.config.enable_reputation:
            return
        self.trust = np.minimum(1.0, self.trust + self.config.reputation_recovery_per_day)
        np.fill_diagonal(self.trust, 1.0)
