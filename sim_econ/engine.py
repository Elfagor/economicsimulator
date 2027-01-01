"""Motore principale della simulazione economica agent-based."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence
import numpy as np

from .config import SimulationConfig
from .learning import compute_agent_wealth, step_evolutionary_learning
from .metrics import compute_gini
from .models import (
    AgentState,
    AgentStrategy,
    DeathEvent,
    ItemSpec,
    ItemType,
    RebellionEvent,
    ReconversionEvent,
    SimulationHistory,
    TradeRecord,
)
from .network import SocialNetwork
from .pricing import (
    compute_desire_level,
    compute_urgency_rate,
    negotiate_barter_trade,
    remaining_period_need,
    tradable_surplus,
    update_commodity_money_scores,
)
from .reconversion import count_active_producers, step_reconversion

_STRATEGY_TO_CODE = {
    AgentStrategy.PRODUCER: 0,
    AgentStrategy.HOARDER: 1,
    AgentStrategy.INTERMEDIARY: 2,
}


class SimulationEngine:
    """Esegue la simulazione passo-passo (oraria/giornaliera) registrando tutte le serie temporali."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.items: List[ItemSpec] = sorted(config.items, key=lambda x: x.item_id)
        self.num_items = len(self.items)
        self.num_agents = len(config.agents)

        if self.num_items == 0 or self.num_agents == 0:
            raise ValueError("La configurazione deve contenere almeno un item e almeno un agente.")

        self.network = SocialNetwork(self.num_agents, config, self.rng)
        self.states: List[AgentState] = self._init_states()
        self.commodity_money_scores = np.zeros(self.num_items, dtype=float)
        self.local_money_scores = np.zeros((self.num_agents, self.num_items), dtype=float)

        # Accumulatore per produzione distribuita nelle ore (evita errori di arrotondamento discreto)
        self._prod_remainder = np.zeros(self.num_agents, dtype=float)
        # Stato RL per agente (usato quando learning_mode == "rl")
        self._rl_q_tables: Dict[int, Dict[AgentStrategy, float]] = {}
        self._prev_fitness = np.zeros(self.num_agents, dtype=float)

        self.trades: List[TradeRecord] = []
        self.deaths: List[DeathEvent] = []
        self.reconversions: List[ReconversionEvent] = []
        self.rebellions: List[RebellionEvent] = []
        self.total_aid_gifts: int = 0
        self.total_redistributed_units: float = 0.0
        self.total_expropriated_units: float = 0.0

    def _init_states(self) -> List[AgentState]:
        base_vals = np.array([max(1e-6, it.base_value) for it in self.items], dtype=float)
        states: List[AgentState] = []
        for ag in sorted(self.config.agents, key=lambda a: a.agent_id):
            st = AgentState(
                spec=ag,
                alive=True,
                inventory=np.zeros(self.num_items, dtype=float),
                consumed_in_period=np.zeros(self.num_items, dtype=float),
                deprivation_hours=np.zeros(self.num_items, dtype=float),
                bid_values=base_vals.copy(),
                ask_values=base_vals.copy(),
                urgency_rates=np.zeros(self.num_items, dtype=float),
                desire_levels=np.zeros(self.num_items, dtype=float),
                current_produced_item=ag.produced_item,
                current_production_qty=float(ag.production_qty),
            )
            for iid, qty in ag.initial_inventory.items():
                if 0 <= iid < self.num_items:
                    st.add_stock(iid, float(qty), 0.0)
            states.append(st)
        return states

    def _produce_step(self, step: int, hour_in_day: int) -> None:
        sched = self.config.production_schedule
        for idx, st in enumerate(self.states):
            if not st.alive or st.current_produced_item is None:
                continue
            if st.reconversion_target is not None or st.current_production_qty <= 0.0:
                continue

            iid = st.current_produced_item
            interval = max(1, st.spec.production_interval_hours)
            eff_qty = max(0.0, st.current_production_qty * st.production_shock_factor)
            qty_to_add = 0.0

            if sched == "start_of_day":
                if step % interval == 0:
                    qty_to_add = eff_qty
            elif sched == "at_agent_hour":
                target_h = st.spec.production_hour % interval
                if step % interval == target_h:
                    qty_to_add = eff_qty
            elif sched == "hourly_distributed":
                exact = eff_qty / interval
                if self.config.allow_fractional_quantities:
                    qty_to_add = exact
                else:
                    self._prod_remainder[idx] += exact
                    whole = int(math.floor(self._prod_remainder[idx] + 1e-9))
                    if whole > 0:
                        qty_to_add = float(whole)
                        self._prod_remainder[idx] -= whole
            else:
                if hour_in_day == 0:
                    qty_to_add = eff_qty

            if qty_to_add > 0.0:
                st.add_stock(iid, qty_to_add, 0.0)
                st.total_produced += qty_to_add

    def _consume_continuous(self) -> None:
        if self.config.consumption_mode != "continuous_and_eod":
            return
        for st in self.states:
            if not st.alive:
                continue
            for iid, req in st.spec.consumption_qty.items():
                if req <= 0.0:
                    continue
                rem = max(0.0, req - st.consumed_in_period[iid])
                if rem > 0.0 and st.inventory[iid] > 0.0:
                    used = st.consume_fifo(iid, rem)
                    st.consumed_in_period[iid] += used

    def _select_wanted_items(self, st: AgentState, alive_mask: np.ndarray) -> List[tuple[int, float]]:
        """Restituisce lista ordinata di (item_id, desired_qty) che l'agente vorrebbe acquistare ora."""
        urgent: List[tuple[float, int, float]] = []
        for it in self.items:
            iid = it.item_id
            req = st.spec.consumption_qty.get(iid, 0.0)
            rem_need = remaining_period_need(st, iid)
            missing = max(0.0, rem_need - st.inventory[iid])
            if missing > 1e-9:
                z = st.spec.max_deprivation_hours.get(iid, math.inf)
                dt = float(st.deprivation_hours[iid])
                rem_time = (z - dt) if math.isfinite(z) else 1e6
                urgent.append((rem_time, iid, missing))

        urgent.sort(key=lambda x: x[0])
        result: List[tuple[int, float]] = [(iid, qty) for _, iid, qty in urgent]

        # Accaparratori, intermediari o detentori di moneta-merce cercano anche beni durevoli oltre il fabbisogno
        wants_extra = self.config.enable_commodity_money or (
            self.config.enable_hoarding_purchases
            and st.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY)
        )
        if self.config.resell_goods_by_anyone and wants_extra:
            for it in self.items:
                iid = it.item_id
                if it.item_type != ItemType.GOOD:
                    continue
                if any(x[0] == iid for x in result):
                    continue
                req = max(1.0, st.spec.consumption_qty.get(iid, 1.0))
                target = 0.0
                if self.config.enable_hoarding_purchases and st.spec.strategy in (
                    AgentStrategy.HOARDER,
                    AgentStrategy.INTERMEDIARY,
                ):
                    target = max(target, st.spec.hoarding_target_days * req)
                if self.config.enable_intermediary_arbitrage and st.spec.strategy == AgentStrategy.INTERMEDIARY:
                    # Arbitraggio: se un vicino ha bid molto alto su un bene durevole, cerca scorte da rivendere
                    nbrs = self.network.get_neighbors(st.spec.agent_id, alive_mask)
                    if nbrs:
                        max_nbr_bid = max(float(self.states[n_id].bid_values[iid]) for n_id in nbrs)
                        if max_nbr_bid >= it.base_value * 1.25:
                            target = max(target, 3.0 * req)
                if self.config.enable_commodity_money and self.local_money_scores[st.spec.agent_id, iid] > 0.15:
                    target = max(target, (1.0 + 2.0 * self.local_money_scores[st.spec.agent_id, iid]) * req)
                extra = target - st.inventory[iid]
                if extra >= (1.0 if not self.config.allow_fractional_quantities else 0.1):
                    result.append((iid, extra))

        return result

    def _trading_step(
        self,
        step: int,
        day: int,
        hour_in_day: int,
        hours_left_in_day: int,
        demand_counts: np.ndarray,
        resale_volumes: np.ndarray,
        agent_demand: np.ndarray,
        agent_resale: np.ndarray,
        traded_prices_sum: np.ndarray,
        traded_qty_sum: np.ndarray,
    ) -> int:
        trades_this_step = 0
        alive_ids = [st.spec.agent_id for st in self.states if st.alive]
        self.rng.shuffle(alive_ids)
        alive_mask = np.array([st.alive for st in self.states], dtype=bool)

        for buyer_id in alive_ids:
            buyer = self.states[buyer_id]
            if not buyer.alive:
                continue

            wanted = self._select_wanted_items(buyer, alive_mask)
            if not wanted:
                continue

            trades_done_by_buyer = 0
            for kid, desired_qty in wanted:
                if trades_done_by_buyer >= self.config.max_trades_per_agent_per_hour:
                    break
                item_bought = self.items[kid]
                req_k = buyer.spec.consumption_qty.get(kid, 0.0)
                if req_k > 0.0:
                    demand_counts[kid] += 1.0
                    agent_demand[buyer_id, kid] += 1.0

                z_k = buyer.spec.max_deprivation_hours.get(kid, math.inf)
                dt_k = float(buyer.deprivation_hours[kid])
                in_crisis = math.isfinite(z_k) and z_k > 0.0 and ((z_k - dt_k) / z_k) <= self.config.crisis_remaining_ratio

                contacts = self.network.select_contacts_for_item(buyer_id, kid, alive_mask, in_crisis)
                still_needed = desired_qty

                for seller_id in contacts:
                    if still_needed <= 1e-9 or trades_done_by_buyer >= self.config.max_trades_per_agent_per_hour:
                        break
                    seller = self.states[seller_id]
                    if not seller.alive:
                        continue

                    if tradable_surplus(seller, item_bought, self.config) <= 1e-9:
                        self.network.ask_referrals(buyer_id, seller_id, kid, self.states)
                        continue

                    # Ordina gli item cedibili dal compratore (prima quelli di cui ha piu surplus / meno bisogno)
                    pay_candidates = []
                    for it_pay in self.items:
                        mid = it_pay.item_id
                        if mid == kid:
                            continue
                        surplus_m = tradable_surplus(buyer, it_pay, self.config)
                        if surplus_m > 1e-9:
                            pay_candidates.append((surplus_m, mid))
                    pay_candidates.sort(key=lambda x: x[0], reverse=True)

                    for _, mid in pay_candidates:
                        if still_needed <= 1e-9:
                            break
                        item_paid = self.items[mid]
                        outcome = negotiate_barter_trade(
                            buyer=buyer,
                            seller=seller,
                            item_bought=item_bought,
                            item_paid=item_paid,
                            desired_qty=still_needed,
                            hours_left_in_day=hours_left_in_day,
                            trust_buyer_to_seller=float(self.network.trust[buyer_id, seller_id]),
                            config=self.config,
                            commodity_money_scores=self.local_money_scores[seller_id],
                        )
                        if outcome is None:
                            continue

                        q_k, q_m, buyer_crisis, gouging_ratio = outcome
                        seller_satiated_on_pay = (remaining_period_need(seller, mid) - seller.inventory[mid]) <= 1e-9
                        # Esegue trasferimento FIFO (preserva l'eta residua dei lotti per i beni deperibili)
                        seller.transfer_fifo_to(buyer, kid, q_k)
                        buyer.transfer_fifo_to(seller, mid, q_m)

                        is_indirect = (seller.current_produced_item != kid) or (buyer.current_produced_item != mid)
                        if is_indirect:
                            resale_volumes[kid] += q_k
                            resale_volumes[mid] += q_m
                            agent_resale[buyer_id, kid] += q_k
                            agent_resale[seller_id, kid] += q_k
                            agent_resale[buyer_id, mid] += q_m
                            agent_resale[seller_id, mid] += q_m

                        # Aggiorna statistiche e reputazione
                        buyer.total_trades_count += 1
                        seller.total_trades_count += 1
                        buyer.total_trade_volume += q_k
                        seller.total_trade_volume += q_m

                        self.network.record_trade_reputation(buyer_id, seller_id, buyer_crisis, gouging_ratio)

                        eff_ratio = q_m / max(1e-9, q_k)
                        traded_prices_sum[kid] += q_m * item_paid.base_value
                        traded_qty_sum[kid] += q_k
                        traded_prices_sum[mid] += q_k * item_bought.base_value
                        traded_qty_sum[mid] += q_m

                        self.trades.append(
                            TradeRecord(
                                step=step,
                                day=day,
                                hour=hour_in_day,
                                buyer_id=buyer_id,
                                seller_id=seller_id,
                                item_bought=kid,
                                qty_bought=q_k,
                                item_paid=mid,
                                qty_paid=q_m,
                                exchange_ratio=eff_ratio,
                                buyer_crisis=buyer_crisis,
                                gouging_ratio=gouging_ratio,
                                is_indirect_resale=is_indirect,
                                seller_satiated_on_payment=seller_satiated_on_pay,
                            )
                        )
                        trades_this_step += 1
                        trades_done_by_buyer += 1
                        still_needed = max(0.0, still_needed - q_k)
                        break

        return trades_this_step

    def _update_bids_and_deprivation(self, step: int, day: int, hour_in_day: int) -> None:
        relax = float(np.clip(self.config.price_relaxation_rate, 0.0, 1.0))

        for st in self.states:
            if not st.alive:
                continue

            for it in self.items:
                iid = it.item_id
                req = st.spec.consumption_qty.get(iid, 0.0)
                if req <= 0.0:
                    st.urgency_rates[iid] = 0.0
                    st.deprivation_hours[iid] = 0.0
                    st.desire_levels[iid] = compute_desire_level(
                        st, it, self.config, float(self.local_money_scores[st.spec.agent_id, iid])
                    )
                    continue

                secured = (st.inventory[iid] + st.consumed_in_period[iid]) >= (req - 1e-9)
                if secured:
                    st.deprivation_hours[iid] = 0.0
                    st.urgency_rates[iid] = 0.0
                    if self.config.enable_bid_relaxation:
                        st.bid_values[iid] = (1.0 - relax) * st.bid_values[iid] + relax * it.base_value
                    st.cumulative_utility += 1.0
                else:
                    # Non ha ancora ottenuto il bene richiesto -> eventuale rialzo offerta y(1+x(t)) e accumulo Δt
                    z = st.spec.max_deprivation_hours.get(iid, math.inf)
                    dt = float(st.deprivation_hours[iid])
                    can_escalate = self.config.enable_bid_escalation and (
                        not self.config.bid_escalation_essentials_only or it.essential
                    )
                    if can_escalate:
                        x_rate = compute_urgency_rate(z, dt, self.config)
                        st.urgency_rates[iid] = x_rate
                        max_bid = it.base_value * self.config.max_bid_multiplier
                        st.bid_values[iid] = min(max_bid, st.bid_values[iid] * (1.0 + x_rate))
                    else:
                        st.urgency_rates[iid] = 0.0

                    st.deprivation_hours[iid] += 1.0
                    if self.config.enable_deprivation_death and math.isfinite(z) and st.deprivation_hours[iid] >= z:
                        st.alive = False
                        st.death_step = step
                        st.death_cause_item = iid
                        st.inventory[:] = 0.0
                        st.item_batches.clear()
                        st.desire_levels[:] = 0.0
                        self.deaths.append(
                            DeathEvent(
                                step=step,
                                day=day,
                                hour=hour_in_day,
                                agent_id=st.spec.agent_id,
                                cause_item=iid,
                                deprivation_hours=float(st.deprivation_hours[iid]),
                            )
                        )
                        break

                if st.alive:
                    st.desire_levels[iid] = compute_desire_level(
                        st, it, self.config, float(self.local_money_scores[st.spec.agent_id, iid])
                    )

    def _period_consumption_and_eod(self, step: int, day: int, hour_in_day: int, ref_prices: np.ndarray) -> None:
        # Consumo di fine periodo (es. entro le 24 per beni giornalieri, o a scadenza periodo specifico)
        for st in self.states:
            if not st.alive:
                continue
            for it in self.items:
                iid = it.item_id
                period_h = max(1, st.spec.consumption_period_hours.get(iid, self.config.hours_per_day))
                if (step + 1) % period_h == 0:
                    req = st.spec.consumption_qty.get(iid, 0.0)
                    rem = max(0.0, req - st.consumed_in_period[iid])
                    if rem > 0.0 and st.inventory[iid] > 0.0:
                        used = st.consume_fifo(iid, rem)
                        st.consumed_in_period[iid] += used
                    st.consumed_in_period[iid] = 0.0

        # Chiusura giornata (mezzanotte): reset capacita immateriale dei servizi + invecchiamento/deperimento beni
        if hour_in_day == self.config.hours_per_day - 1:
            for st in self.states:
                if not st.alive:
                    continue
                for it in self.items:
                    iid = it.item_id
                    if it.item_type == ItemType.SERVICE and self.config.services_expire_eod:
                        st.inventory[iid] = 0.0
                        st.item_batches[iid] = []
                    elif it.item_type == ItemType.GOOD and self.config.apply_good_durability_eod:
                        st.age_and_expire_goods(iid, it.shelf_life_days, it.durability)
                        if not self.config.allow_fractional_quantities and it.durability >= 1.0 - 1e-12:
                            st.inventory[iid] = float(round(st.inventory[iid], 6))

            self.network.daily_recovery()
            if self.config.enable_wealth_redistribution:
                self._wealth_redistribution_step(day, ref_prices)
            step_evolutionary_learning(
                day=day + 1,
                states=self.states,
                items=self.items,
                ref_prices=ref_prices,
                network=self.network,
                config=self.config,
                rng=self.rng,
                rl_q_tables=self._rl_q_tables,
                prev_fitness=self._prev_fitness,
            )

    def run(
        self,
        step_hook: Optional[Callable[[int, "SimulationEngine"], None]] = None,
        post_step_hook: Optional[Callable[[int, "SimulationEngine", np.ndarray], None]] = None,
    ) -> SimulationHistory:
        """Esegue l'intera simulazione e restituisce SimulationHistory."""
        total_steps = self.config.total_steps
        h_per_day = max(1, self.config.hours_per_day)

        steps_arr = np.arange(total_steps, dtype=int)
        days_arr = steps_arr // h_per_day
        hours_arr = steps_arr % h_per_day

        rec_full = bool(self.config.record_agent_item_tensors)
        if rec_full:
            avail_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
            accum_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
            desire_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
            bid_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
            urg_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
            depr_hist = np.zeros((total_steps, self.num_agents, self.num_items), dtype=float)
        else:
            avail_hist = np.zeros((0, 0, 0), dtype=float)
            accum_hist = np.zeros((0, 0, 0), dtype=float)
            desire_hist = np.zeros((0, 0, 0), dtype=float)
            bid_hist = np.zeros((0, 0, 0), dtype=float)
            urg_hist = np.zeros((0, 0, 0), dtype=float)
            depr_hist = np.zeros((0, 0, 0), dtype=float)

        step_avail = np.zeros((self.num_agents, self.num_items), dtype=float)
        step_accum = np.zeros((self.num_agents, self.num_items), dtype=float)
        step_desire = np.zeros((self.num_agents, self.num_items), dtype=float)

        tot_avail_item = np.zeros((total_steps, self.num_items), dtype=float)
        tot_accum_item = np.zeros((total_steps, self.num_items), dtype=float)
        mean_desire_item = np.zeros((total_steps, self.num_items), dtype=float)
        max_desire_item = np.zeros((total_steps, self.num_items), dtype=float)
        mean_price_item = np.zeros((total_steps, self.num_items), dtype=float)
        money_score_hist = np.zeros((total_steps, self.num_items), dtype=float)
        active_prod_hist = np.zeros((total_steps, self.num_items), dtype=int)

        alive_hist = np.zeros((total_steps, self.num_agents), dtype=bool)
        wealth_hist = np.zeros((total_steps, self.num_agents), dtype=float)
        strat_hist = np.zeros((total_steps, self.num_agents), dtype=int)
        prod_item_hist = np.zeros((total_steps, self.num_agents), dtype=int)

        alive_count = np.zeros(total_steps, dtype=int)
        trades_per_step = np.zeros(total_steps, dtype=int)
        gini_wealth = np.zeros(total_steps, dtype=float)
        mean_stress_hist = np.zeros(total_steps, dtype=float)
        rebellions_per_step = np.zeros(total_steps, dtype=int)

        base_prices = np.array([it.base_value for it in self.items], dtype=float)
        last_ref_prices = base_prices.copy()

        for step in range(total_steps):
            day = int(days_arr[step])
            hour = int(hours_arr[step])
            hours_left = h_per_day - 1 - hour

            demand_counts = np.zeros(self.num_items, dtype=float)
            resale_volumes = np.zeros(self.num_items, dtype=float)
            agent_demand = np.zeros((self.num_agents, self.num_items), dtype=float)
            agent_resale = np.zeros((self.num_agents, self.num_items), dtype=float)
            traded_prices_sum = np.zeros(self.num_items, dtype=float)
            traded_qty_sum = np.zeros(self.num_items, dtype=float)

            # 0. Eventuale hook esterno pre-step (es. disturbi/controllo EJOR)
            if step_hook is not None:
                step_hook(step, self)

            # 1. Produzione
            self._produce_step(step, hour)

            # 2. Consumo continuo (se abilitato)
            self._consume_continuous()

            # 3. Scambi e baratto su rete / mercato
            n_trades = self._trading_step(
                step=step,
                day=day,
                hour_in_day=hour,
                hours_left_in_day=hours_left,
                demand_counts=demand_counts,
                resale_volumes=resale_volumes,
                agent_demand=agent_demand,
                agent_resale=agent_resale,
                traded_prices_sum=traded_prices_sum,
                traded_qty_sum=traded_qty_sum,
            )

            # 3b. Aiuto reciproco / altruismo verso vicini in crisi
            if self.config.enable_altruism:
                self._altruism_step()

            # 4. Aggiornamento moneta-merce endogena (globale solo in central_market, altrimenti strettamente locale)
            if self.config.enable_commodity_money:
                if self.config.central_market:
                    self.commodity_money_scores = update_commodity_money_scores(
                        self.commodity_money_scores, demand_counts, resale_volumes, self.items, self.config
                    )
                    self.local_money_scores[:] = self.commodity_money_scores
                else:
                    alive_mask_m = np.array([s.alive for s in self.states], dtype=bool)
                    for st in self.states:
                        if not st.alive:
                            continue
                        aid = st.spec.agent_id
                        nbrs = self.network.get_neighbors(aid, alive_mask_m)
                        loc_d = agent_demand[aid].copy()
                        loc_r = agent_resale[aid].copy()
                        for nid in nbrs:
                            loc_d += agent_demand[nid]
                            loc_r += agent_resale[nid]
                        self.local_money_scores[aid] = update_commodity_money_scores(
                            self.local_money_scores[aid], loc_d, loc_r, self.items, self.config
                        )
                    if np.any(alive_mask_m):
                        self.commodity_money_scores = np.mean(self.local_money_scores[alive_mask_m], axis=0)

            # 4b. Calcolo stress (necessita + disparita ricchezza) ed eventuale ribellione / espropriazione
            n_rebellions = self._update_stress_and_rebellion(step, day, hour, last_ref_prices)

            # 5. Aggiornamento offerte y(1+x), desiderio, privazione Δt e morti
            self._update_bids_and_deprivation(step, day, hour)

            # 6. Prezzi di riferimento correnti e aggiornamento ask_values verso mercato
            ref_prices = base_prices.copy()
            for iid in range(self.num_items):
                if traded_qty_sum[iid] > 0:
                    ref_prices[iid] = traded_prices_sum[iid] / traded_qty_sum[iid]
                else:
                    alive_bids = [st.bid_values[iid] for st in self.states if st.alive]
                    if alive_bids:
                        ref_prices[iid] = float(np.median(alive_bids))
            last_ref_prices = ref_prices.copy()
            if self.config.enable_ask_price_adaptation:
                if self.config.central_market:
                    for st in self.states:
                        if st.alive:
                            st.ask_values = 0.85 * st.ask_values + 0.15 * ref_prices
                else:
                    alive_mask_local = np.array([s.alive for s in self.states], dtype=bool)
                    for st in self.states:
                        if not st.alive:
                            continue
                        nbrs = self.network.get_neighbors(st.spec.agent_id, alive_mask_local)
                        if nbrs:
                            local_ref = np.median([self.states[n_id].bid_values for n_id in nbrs], axis=0)
                            st.ask_values = 0.85 * st.ask_values + 0.15 * local_ref

            # 7. Riconversione produttiva
            reconv_events = step_reconversion(step, self.states, self.items, self.network, self.config)
            self.reconversions.extend(reconv_events)

            # 8. Consumo di fine periodo, scadenza servizi a mezzanotte e apprendimento
            self._period_consumption_and_eod(step, day, hour, ref_prices)

            # 9. Registrazione snapshot storia
            step_avail.fill(0.0)
            step_accum.fill(0.0)
            step_desire.fill(0.0)
            for a_idx, st in enumerate(self.states):
                alive_hist[step, a_idx] = st.alive
                strat_hist[step, a_idx] = _STRATEGY_TO_CODE[st.spec.strategy]
                prod_item_hist[step, a_idx] = st.current_produced_item if st.current_produced_item is not None else -1

                if st.alive:
                    step_avail[a_idx, :] = st.inventory
                    for iid in range(self.num_items):
                        period_h = max(1, st.spec.consumption_period_hours.get(iid, h_per_day))
                        if (step + 1) % period_h == 0:
                            step_accum[a_idx, iid] = st.inventory[iid]
                        else:
                            rem_need = remaining_period_need(st, iid)
                            step_accum[a_idx, iid] = max(0.0, st.inventory[iid] - rem_need)
                    step_desire[a_idx, :] = st.desire_levels
                    wealth_hist[step, a_idx] = compute_agent_wealth(st, ref_prices)
                    if rec_full:
                        bid_hist[step, a_idx, :] = st.bid_values
                        urg_hist[step, a_idx, :] = st.urgency_rates
                        depr_hist[step, a_idx, :] = st.deprivation_hours

            if rec_full:
                avail_hist[step, :, :] = step_avail
                accum_hist[step, :, :] = step_accum
                desire_hist[step, :, :] = step_desire

            alive_mask = alive_hist[step]
            n_alive = int(np.sum(alive_mask))
            alive_count[step] = n_alive
            trades_per_step[step] = n_trades

            tot_avail_item[step, :] = np.sum(step_avail, axis=0)
            tot_accum_item[step, :] = np.sum(step_accum, axis=0)
            if n_alive > 0:
                mean_desire_item[step, :] = np.mean(step_desire[alive_mask, :], axis=0)
                max_desire_item[step, :] = np.max(step_desire[alive_mask, :], axis=0)
                gini_wealth[step] = compute_gini(wealth_hist[step, alive_mask])
                mean_stress_hist[step] = float(np.mean([st.stress_level for st in self.states if st.alive]))
            rebellions_per_step[step] = n_rebellions
            mean_price_item[step, :] = ref_prices

            if post_step_hook is not None:
                post_step_hook(step, self, ref_prices)
            money_score_hist[step, :] = self.commodity_money_scores
            active_prod_hist[step, :] = count_active_producers(self.states, self.num_items)

        return SimulationHistory(
            steps=steps_arr,
            days=days_arr,
            hours=hours_arr,
            item_names=[it.name for it in self.items],
            item_types=[it.item_type.value for it in self.items],
            agent_names=[st.spec.name for st in self.states],
            available_inventory=avail_hist,
            accumulated_surplus=accum_hist,
            desire_level=desire_hist,
            bid_values=bid_hist,
            urgency_rate=urg_hist,
            deprivation_hours=depr_hist,
            total_available_by_item=tot_avail_item,
            total_accumulated_by_item=tot_accum_item,
            mean_desire_by_item=mean_desire_item,
            max_desire_by_item=max_desire_item,
            mean_price_index_by_item=mean_price_item,
            commodity_money_score=money_score_hist,
            active_producers_by_item=active_prod_hist,
            alive_mask=alive_hist,
            agent_wealth_value=wealth_hist,
            agent_strategy_code=strat_hist,
            agent_produced_item=prod_item_hist,
            alive_count=alive_count,
            trades_per_step=trades_per_step,
            gini_wealth=gini_wealth,
            trades=self.trades,
            deaths=self.deaths,
            reconversions=self.reconversions,
            rebellions=self.rebellions,
            total_aid_gifts=self.total_aid_gifts,
            total_redistributed_units=self.total_redistributed_units,
            total_rebellions=len(self.rebellions),
            total_expropriated_units=self.total_expropriated_units,
            mean_stress=mean_stress_hist,
            rebellions_per_step=rebellions_per_step,
            final_adjacency=self.network.adjacency.copy(),
            final_trust=self.network.trust.copy(),
        )

    def _update_stress_and_rebellion(
        self, step: int, day: int, hour: int, ref_prices: np.ndarray
    ) -> int:
        """Calcola lo stress (bisogno + disparita) e gestisce eventuali ribellioni con espropriazione."""
        alive_mask = np.array([st.alive for st in self.states], dtype=bool)
        if not np.any(alive_mask):
            return 0

        wealths = np.array([compute_agent_wealth(st, ref_prices) for st in self.states], dtype=float)
        w_ineq = float(np.clip(self.config.rebellion_inequality_weight, 0.0, 1.0))

        # 1. Aggiorna stress per tutti gli agenti vivi
        for st in self.states:
            if not st.alive:
                st.stress_level = 0.0
                continue
            if st.rebellion_cooldown > 0:
                st.rebellion_cooldown -= 1

            aid = st.spec.agent_id
            need_stress = 0.0
            for it in self.items:
                iid = it.item_id
                req = st.spec.consumption_qty.get(iid, 0.0)
                if req <= 0.0:
                    continue
                secured = (st.inventory[iid] + st.consumed_in_period[iid]) >= (req - 1e-9)
                if not secured:
                    z = st.spec.max_deprivation_hours.get(iid, math.inf)
                    if math.isfinite(z) and z > 0.0:
                        need_stress = max(need_stress, min(1.0, float(st.deprivation_hours[iid]) / z))
                    else:
                        need_stress = max(need_stress, 0.25)

            nbrs = self.network.get_neighbors(aid, alive_mask)
            if nbrs:
                max_nbr_w = max(float(wealths[n_id]) for n_id in nbrs)
            else:
                max_nbr_w = float(np.max(wealths[alive_mask]))

            if max_nbr_w > 1e-9 and max_nbr_w > wealths[aid]:
                disp_stress = float((max_nbr_w - wealths[aid]) / max_nbr_w)
            else:
                disp_stress = 0.0

            st.stress_level = float(np.clip((1.0 - w_ineq) * need_stress + w_ineq * disp_stress, 0.0, 1.0))

        if not self.config.enable_rebellion:
            return 0

        rebellions_now = 0
        seize_frac = float(np.clip(self.config.rebellion_seize_fraction, 0.05, 0.95))
        thresh = float(self.config.rebellion_stress_threshold)

        rebel_ids = [st.spec.agent_id for st in self.states if st.alive]
        self.rng.shuffle(rebel_ids)

        for rid in rebel_ids:
            rebel = self.states[rid]
            if not rebel.alive or rebel.rebellion_cooldown > 0:
                continue
            effective_drive = float(rebel.spec.rebellion_propensity * rebel.stress_level)
            if effective_drive < thresh:
                continue

            nbrs = self.network.get_neighbors(rid, alive_mask)
            if not nbrs:
                continue

            # Bersaglio: vicino vivo piu ricco con ricchezza significativamente maggiore e scorte di beni
            candidates = [n_id for n_id in nbrs if self.states[n_id].alive and wealths[n_id] > wealths[rid] * 1.20]
            if not candidates:
                continue
            target_id = max(candidates, key=lambda n_id: float(wealths[n_id]))
            target = self.states[target_id]

            # Forza collettiva: altri vicini stressati aumentano la probabilita di successo
            stressed_allies = sum(
                1 for n_id in nbrs if self.states[n_id].alive and self.states[n_id].stress_level >= 0.45
            )
            p_success = min(0.95, 0.50 + 0.12 * stressed_allies)
            if self.rng.random() >= p_success:
                rebel.rebellion_cooldown = max(1, self.config.rebellion_cooldown_hours // 2)
                continue

            # Espropriazione di beni durevoli in eccesso rispetto alla riserva vitale del bersaglio
            # Priorita ai beni essenziali mancanti al ribelle
            good_items = [it for it in self.items if it.item_type == ItemType.GOOD]
            good_items.sort(
                key=lambda it: (
                    0 if (it.essential and remaining_period_need(rebel, it.item_id) > rebel.inventory[it.item_id]) else 1,
                    -it.base_value,
                )
            )
            seized_total = 0.0
            for it in good_items:
                iid = it.item_id
                target_reserve = target.spec.consumption_qty.get(iid, 0.0)
                excess = max(0.0, target.inventory[iid] - target_reserve)
                take = excess * seize_frac
                if not self.config.allow_fractional_quantities:
                    take = float(int(math.floor(take + 1e-9)))
                    if take < 1.0 and excess >= 2.0:
                        take = 1.0
                if take <= 1e-9:
                    continue
                moved = target.transfer_fifo_to(rebel, iid, take)
                seized_total += moved

            if seized_total > 0.0:
                rebellions_now += 1
                self.total_expropriated_units += seized_total
                rebel.rebellion_cooldown = max(1, self.config.rebellion_cooldown_hours)
                self.rebellions.append(
                    RebellionEvent(
                        step=step,
                        day=day,
                        hour=hour,
                        rebel_id=rid,
                        target_id=target_id,
                        seized_units=seized_total,
                        stress=rebel.stress_level,
                    )
                )
                if self.config.enable_reputation:
                    self.network.trust[target_id, rid] = 0.0
                    self.network.trust[rid, target_id] = max(0.0, self.network.trust[rid, target_id] - 0.40)

        return rebellions_now

    def _altruism_step(self) -> None:
        """Gli agenti non predatori con surplus cedono gratuitamente una quota ai vicini in crisi."""
        frac = float(np.clip(self.config.altruism_gift_fraction, 0.0, 1.0))
        if frac <= 0.0:
            return
        alive_mask = np.array([st.alive for st in self.states], dtype=bool)
        for needy in self.states:
            if not needy.alive:
                continue
            nid = needy.spec.agent_id
            for it in self.items:
                if not it.essential:
                    continue
                iid = it.item_id
                req = needy.spec.consumption_qty.get(iid, 0.0)
                if req <= 0.0:
                    continue
                rem_need = max(0.0, remaining_period_need(needy, iid) - needy.inventory[iid])
                if rem_need <= 1e-9:
                    continue
                z = needy.spec.max_deprivation_hours.get(iid, math.inf)
                if not (math.isfinite(z) and z > 0.0):
                    continue
                in_crisis = ((z - float(needy.deprivation_hours[iid])) / z) <= self.config.crisis_remaining_ratio
                if not in_crisis:
                    continue

                neighbors = self.network.get_neighbors(nid, alive_mask)
                self.rng.shuffle(neighbors)
                for hid in neighbors:
                    helper = self.states[hid]
                    if not helper.alive:
                        continue
                    if helper.spec.strategy == AgentStrategy.HOARDER and self.config.enable_scarcity_predation:
                        continue
                    if self.config.enable_reputation and self.network.trust[hid, nid] < self.config.boycott_trust_threshold:
                        continue
                    surplus = tradable_surplus(helper, it, self.config)
                    max_gift = surplus * frac
                    if not self.config.allow_fractional_quantities:
                        gift = float(min(int(math.floor(rem_need + 1e-9)), int(math.floor(max_gift + 1e-9))))
                        if gift < 1.0 and surplus >= 2.0 and rem_need >= 1.0:
                            gift = 1.0
                    else:
                        gift = min(rem_need, max_gift)
                    if gift <= 1e-9:
                        continue

                    transferred = helper.transfer_fifo_to(needy, iid, gift)
                    if transferred > 0.0:
                        self.total_aid_gifts += 1
                        if self.config.enable_reputation:
                            self.network.trust[nid, hid] = min(1.0, self.network.trust[nid, hid] + 0.10)
                        rem_need = max(0.0, rem_need - transferred)
                        if rem_need <= 1e-9:
                            break

    def _wealth_redistribution_step(self, day: int, ref_prices: np.ndarray) -> None:
        """Prelievo progressivo a fine giornata sul surplus di beni accumulati e ridistribuzione ai piu poveri."""
        interval = max(1, int(self.config.redistribution_interval_days))
        if (day + 1) % interval != 0:
            return
        rate = float(np.clip(self.config.redistribution_rate, 0.0, 0.9))
        if rate <= 0.0:
            return

        alive_states = [st for st in self.states if st.alive]
        if len(alive_states) <= 1:
            return

        wealths = {st.spec.agent_id: compute_agent_wealth(st, ref_prices) for st in alive_states}
        mean_w = float(np.mean(list(wealths.values())))
        if mean_w <= 1e-9:
            return

        # Raccoglie quota di surplus accumulato (oltre una riserva operativa di 3 giorni) dai piu ricchi (> 1.25x media)
        pool: Dict[int, List[tuple[float, float]]] = {}
        for st in alive_states:
            if wealths[st.spec.agent_id] <= mean_w * 1.25:
                continue
            for it in self.items:
                if it.item_type != ItemType.GOOD:
                    continue
                iid = it.item_id
                req_reserve = max(1.0, st.spec.consumption_qty.get(iid, 0.0)) * 3.0
                excess = max(0.0, st.inventory[iid] - req_reserve)
                take = excess * rate
                if not self.config.allow_fractional_quantities:
                    take = float(int(math.floor(take + 1e-9)))
                if take <= 1e-9:
                    continue
                batches = st.item_batches.get(iid, [[float(st.inventory[iid]), 0.0]])
                avg_age = float(np.mean([b[1] for b in batches])) if batches else 0.0
                taken = st.consume_fifo(iid, take)
                if taken > 0.0:
                    pool.setdefault(iid, []).append((taken, avg_age))
                    self.total_redistributed_units += taken

        if not pool:
            return

        # Distribuisce prima a chi ha bisogno/privazione di quell'item specifico, poi ai piu poveri
        for iid, chunks in pool.items():
            total_qty = sum(c[0] for c in chunks)
            avg_age = sum(c[0] * c[1] for c in chunks) / max(1e-9, total_qty)
            recipients = sorted(
                alive_states,
                key=lambda s: (
                    -float(s.deprivation_hours[iid]),
                    -max(0.0, s.spec.consumption_qty.get(iid, 0.0) - s.inventory[iid]),
                    wealths[s.spec.agent_id],
                ),
            )
            n_recip = max(1, min(len(recipients), max(1, len(recipients) // 2)))
            if not self.config.allow_fractional_quantities:
                per_head = int(total_qty) // n_recip
                rem = int(total_qty) % n_recip
                for idx in range(n_recip):
                    give = float(per_head + (1 if idx < rem else 0))
                    if give > 0:
                        recipients[idx].add_stock(iid, give, avg_age)
            else:
                give = total_qty / n_recip
                for idx in range(n_recip):
                    recipients[idx].add_stock(iid, give, avg_age)
