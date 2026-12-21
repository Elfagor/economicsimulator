"""Motore di valutazione, urgenza biologica, moneta-merce endogena e baratto a rapporti variabili."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple
import numpy as np

from .config import SimulationConfig
from .models import AgentState, AgentStrategy, ItemSpec, ItemType


def compute_urgency_rate(z_hours: float, dt_hours: float, config: SimulationConfig) -> float:
    """Calcola x_{i,k}(t) secondo urgenza costante o iperbolica x_0 * (1 / (z - Δt))^alpha."""
    x0 = float(config.base_bid_increment_x0)
    if config.urgency_mode == "constant" or not math.isfinite(z_hours) or z_hours <= 0.0:
        return x0

    rem = max(config.urgency_epsilon, z_hours - dt_hours)
    rate = x0 * ((1.0 / rem) ** config.urgency_alpha)
    if config.urgency_normalize_by_z:
        rate *= z_hours ** config.urgency_alpha
    return float(min(rate, 10.0))


def remaining_period_need(state: AgentState, item_id: int) -> float:
    """Quantita di item_id ancora necessaria all'agente nel periodo corrente."""
    req = state.spec.consumption_qty.get(item_id, 0.0)
    return max(0.0, req - state.consumed_in_period[item_id])


def can_sell_item(state: AgentState, item: ItemSpec, config: SimulationConfig) -> bool:
    """Verifica l'asimmetria ontologica: chi puo vendere beni vs servizi."""
    if item.item_type == ItemType.SERVICE:
        if config.services_producer_only:
            return state.current_produced_item == item.item_id
        return True
    # ItemType.GOOD
    if config.resell_goods_by_anyone:
        return True
    return state.current_produced_item == item.item_id


def tradable_surplus(
    state: AgentState,
    item: ItemSpec,
    config: SimulationConfig,
) -> float:
    """Quantita vendibile oltre il fabbisogno protetto del periodo corrente."""
    if not can_sell_item(state, item, config):
        return 0.0
    protected = remaining_period_need(state, item.item_id)
    # Un accaparratore protegge anche una quota di scorta se ha un target, a meno che non venda in crisi altrui
    return max(0.0, float(state.inventory[item.item_id] - protected))


def compute_desire_level(
    state: AgentState,
    item: ItemSpec,
    config: SimulationConfig,
    commodity_money_score: float,
) -> float:
    """Calcola un indice chiaro di desiderio per bene/servizio (0 se sazio e non accaparratore)."""
    iid = item.item_id
    req = state.spec.consumption_qty.get(iid, 0.0)
    rem_need = remaining_period_need(state, iid)
    inv_gap = max(0.0, rem_need - state.inventory[iid])

    base_v = max(1e-6, item.base_value)
    bid_ratio = state.bid_values[iid] / base_v

    need_desire = 0.0
    if req > 0.0 and inv_gap > 1e-9:
        z = state.spec.max_deprivation_hours.get(iid, math.inf)
        dt = float(state.deprivation_hours[iid])
        urgency_boost = 1.0
        if math.isfinite(z) and z > 0.0:
            rem_frac = max(0.02, (z - dt) / z)
            urgency_boost = 1.0 / rem_frac
        need_desire = (inv_gap / req) * bid_ratio * urgency_boost

    hoard_desire = 0.0
    if item.item_type == ItemType.GOOD and config.resell_goods_by_anyone:
        if state.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY) and req > 0.0:
            target = state.spec.hoarding_target_days * req
            if state.inventory[iid] < target:
                hoard_desire += 0.35 * ((target - state.inventory[iid]) / max(1e-6, target))
        if config.enable_commodity_money and commodity_money_score > 0.05:
            hoard_desire += 0.25 * commodity_money_score * item.effective_durability()

    return float(need_desire + hoard_desire)


def update_commodity_money_scores(
    prev_scores: np.ndarray,
    demand_counts: np.ndarray,
    resale_volumes: np.ndarray,
    items: Sequence[ItemSpec],
    config: SimulationConfig,
) -> np.ndarray:
    """Aggiorna il punteggio di emergenza endogena come moneta-merce per ogni item."""
    num_items = len(items)
    raw = np.zeros(num_items, dtype=float)
    max_dem = max(1.0, float(np.max(demand_counts)))
    max_res = max(1.0, float(np.max(resale_volumes)))

    for idx, it in enumerate(items):
        if it.item_type == ItemType.SERVICE:
            raw[idx] = 0.0
            continue
        dur = it.effective_durability()
        dem_norm = float(demand_counts[idx]) / max_dem
        res_norm = float(resale_volumes[idx]) / max_res
        resale_bonus = 1.0 if config.resell_goods_by_anyone else 0.0
        raw[idx] = dur * (0.60 * dem_norm + 0.40 * res_norm * resale_bonus)

    alpha = float(np.clip(config.commodity_money_ema_alpha, 0.01, 1.0))
    return (1.0 - alpha) * prev_scores + alpha * raw


def seller_valuation_for_payment(
    seller: AgentState,
    pay_item: ItemSpec,
    hours_left_in_day: int,
    config: SimulationConfig,
    commodity_money_scores: np.ndarray,
    seller_produces_service: bool = False,
) -> float:
    """Quanto vale 1 unita di pay_item per il venditore (consumo diretto o moneta-merce/riserva)."""
    mid = pay_item.item_id
    rem_need = remaining_period_need(seller, mid)
    unmet = max(0.0, rem_need - seller.inventory[mid])

    if unmet > 1e-9:
        return float(seller.bid_values[mid])

    # Se il venditore e gia sazio di pay_item:
    if pay_item.item_type == ItemType.SERVICE:
        # I servizi non sono accumulabili ne rivendibili da terzi -> valore 0 se gia sazio
        return 0.0

    # Beni accumulabili: possono valere come riserva di valore / moneta-merce / accaparramento
    if not config.resell_goods_by_anyone:
        return 0.0

    dur = pay_item.effective_durability()
    if dur <= 1e-9:
        return 0.0
    score = float(commodity_money_scores[mid]) if config.enable_commodity_money else 0.0
    # Un bene durevole conserva valore per gli scambi futuri; la liquidita (moneta-merce) ne alza l'accettabilita
    ref_v = max(pay_item.base_value, 0.5 * (pay_item.base_value + float(seller.ask_values[mid])))
    reserve_val = 0.0

    if config.enable_commodity_money:
        liq_factor = 0.45 + 0.55 * min(1.0, score * config.commodity_money_sensitivity)
        reserve_val = max(reserve_val, ref_v * dur * liq_factor)

    if seller.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY):
        hoard_factor = 0.60 + 0.20 * min(2.0, seller.spec.markup_aggression)
        reserve_val = max(reserve_val, ref_v * dur * hoard_factor)

    # Chi produce un servizio deperibile vicino a mezzanotte accetta qualsiasi bene durevole pur di non perdere il lavoro
    if (
        seller_produces_service
        and config.services_expire_eod
        and config.enable_service_eod_discount
        and hours_left_in_day <= max(2, config.hours_per_day // 4)
    ):
        eod_desperation = 1.0 - (hours_left_in_day / max(1, config.hours_per_day))
        reserve_val = max(reserve_val, ref_v * dur * (0.40 + 0.55 * eod_desperation))

    return float(reserve_val)


def negotiate_barter_trade(
    buyer: AgentState,
    seller: AgentState,
    item_bought: ItemSpec,
    item_paid: ItemSpec,
    desired_qty: float,
    hours_left_in_day: int,
    trust_buyer_to_seller: float,
    config: SimulationConfig,
    commodity_money_scores: np.ndarray,
) -> Optional[Tuple[float, float, bool, float]]:
    """
    Negozia uno scambio bilaterale (baratto diretto o via bene-riserva).
    Restituisce (qty_bought, qty_paid, buyer_in_crisis, gouging_ratio) oppure None.
    """
    kid = item_bought.item_id
    mid = item_paid.item_id
    if kid == mid:
        return None

    seller_avail = tradable_surplus(seller, item_bought, config)
    buyer_avail_pay = tradable_surplus(buyer, item_paid, config)
    if seller_avail <= 1e-9 or buyer_avail_pay <= 1e-9:
        return None

    # Stato di crisi biologica del compratore su kid
    z_k = buyer.spec.max_deprivation_hours.get(kid, math.inf)
    dt_k = float(buyer.deprivation_hours[kid])
    buyer_in_crisis = False
    if math.isfinite(z_k) and z_k > 0.0:
        buyer_in_crisis = ((z_k - dt_k) / z_k) <= config.crisis_remaining_ratio

    # Valore di offerta del compratore per 1 unita di kid rispetto al costo soggettivo di cedere mid
    buyer_cost_m = max(1e-6, buyer.ask_values[mid])
    trust_mult = 1.0
    if config.enable_reputation and not buyer_in_crisis:
        # In tempo di pace, bassa fiducia riduce l'offerta verso il venditore
        trust_mult = 0.5 + 0.5 * float(np.clip(trust_buyer_to_seller, 0.0, 1.0))

    buyer_max_m_per_k = (buyer.bid_values[kid] * trust_mult) / buyer_cost_m

    # Valore minimo richiesto dal venditore per 1 unita di kid
    seller_produces_service = (
        item_bought.item_type == ItemType.SERVICE
        and seller.current_produced_item == item_bought.item_id
    )
    seller_val_m = seller_valuation_for_payment(
        seller,
        item_paid,
        hours_left_in_day,
        config,
        commodity_money_scores,
        seller_produces_service=seller_produces_service,
    )
    if seller_val_m <= 1e-9:
        return None

    seller_ask_k = float(seller.ask_values[kid])

    # Crollo potere contrattuale di fine giornata per chi vende un servizio deperibile
    if item_bought.item_type == ItemType.SERVICE and config.services_expire_eod and config.enable_service_eod_discount:
        day_frac_left = max(0.0, hours_left_in_day / max(1, config.hours_per_day))
        decay = max(config.service_eod_floor_ratio, day_frac_left ** config.service_eod_discount_power)
        seller_ask_k *= decay

    # Predazione da scarsita:
    # 1) In crisi del compratore: hoarder/intermediario applica forte sovrapprezzo per estrarre surplus
    # 2) In tempo di pace: un hoarder con scorte di bene essenziale trattiene l'offerta chiedendo un premio
    gouging_mult = 1.0
    if config.enable_scarcity_predation:
        if buyer_in_crisis:
            if seller.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY):
                gouging_mult = 1.0 + config.predation_markup_factor * (0.5 + seller.spec.markup_aggression)
            else:
                gouging_mult = 1.0 + 0.25 * config.predation_markup_factor
            seller_ask_k *= gouging_mult
        elif (
            config.hoarder_withhold_in_peace
            and seller.spec.strategy == AgentStrategy.HOARDER
            and item_bought.item_type == ItemType.GOOD
            and item_bought.essential
        ):
            req_s = max(1.0, seller.spec.consumption_qty.get(kid, 1.0))
            hoard_cap = max(req_s, seller.spec.hoarding_target_days * req_s)
            if seller.inventory[kid] <= hoard_cap:
                seller_ask_k *= 1.0 + 0.75 * max(0.3, seller.spec.markup_aggression)

    seller_min_m_per_k = seller_ask_k / seller_val_m

    if buyer_max_m_per_k + 1e-12 < seller_min_m_per_k:
        return None

    # Rapporto di scambio concordato (media geometrica pesata dal potere contrattuale)
    # Peso verso buyer_max se compratore in crisi, verso seller_min se servizio vicino a mezzanotte
    w_seller = 0.5
    if buyer_in_crisis:
        w_seller = 0.88 if seller.spec.strategy in (AgentStrategy.HOARDER, AgentStrategy.INTERMEDIARY) else 0.75
    elif (
        item_bought.item_type == ItemType.SERVICE
        and config.services_expire_eod
        and config.enable_service_eod_discount
        and hours_left_in_day <= 3
    ):
        w_seller = 0.20

    ratio_m_per_k = (seller_min_m_per_k ** (1.0 - w_seller)) * (buyer_max_m_per_k ** w_seller)
    ratio_m_per_k = max(seller_min_m_per_k, min(buyer_max_m_per_k, ratio_m_per_k))

    max_k_by_pay = buyer_avail_pay / max(1e-9, ratio_m_per_k)
    q_k = min(desired_qty, seller_avail, max_k_by_pay)
    if q_k <= 1e-9:
        return None

    if config.allow_fractional_quantities:
        q_m = q_k * ratio_m_per_k
        if q_m > buyer_avail_pay + 1e-9:
            q_m = buyer_avail_pay
            q_k = q_m / max(1e-9, ratio_m_per_k)
    else:
        # Scambio discreto a rapporto intero variabile (es. 123 A per 72 B, o 1:1 alla pari)
        q_k_int = int(math.floor(q_k + 1e-9))
        if q_k_int < 1:
            return None
        chosen: Optional[Tuple[int, int]] = None
        # Prova prima la quantita richiesta poi riduci; se 1 unita non e divisibile, prova piccoli pacchetti fino a 5
        cand_ks = list(range(q_k_int, 0, -1))
        if q_k_int == 1 and int(math.floor(seller_avail + 1e-9)) >= 2:
            max_bundle = min(5, int(math.floor(seller_avail + 1e-9)))
            cand_ks.extend(range(2, max_bundle + 1))

        for tk in cand_ks:
            low_m = max(1, int(math.ceil(tk * seller_min_m_per_k * 0.95 - 1e-9)))
            high_m = int(math.floor(tk * buyer_max_m_per_k * 1.05 + 1e-9))
            max_afford_m = int(math.floor(buyer_avail_pay + 1e-9))
            upper_m = min(high_m, max_afford_m)
            if low_m <= upper_m:
                target_m = int(round(tk * ratio_m_per_k))
                tm = max(low_m, min(upper_m, target_m))
                chosen = (tk, tm)
                break

        if chosen is None:
            return None
        q_k = float(chosen[0])
        q_m = float(chosen[1])

    baseline_ratio = item_bought.base_value / max(1e-6, item_paid.base_value)
    effective_ratio = q_m / max(1e-9, q_k)
    gouging_ratio = effective_ratio / max(1e-9, baseline_ratio)

    return q_k, q_m, buyer_in_crisis, gouging_ratio
