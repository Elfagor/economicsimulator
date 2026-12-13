"""Preset parametrici: dal caso 1-1-1-1 stazionario fino a economie complesse."""

from __future__ import annotations

import math
from typing import Dict, List
import numpy as np

from .config import SimulationConfig
from .models import AgentSpec, AgentStrategy, ItemSpec, ItemType


def preset_stationary_1111(num_days: int = 15, seed: int = 42) -> SimulationConfig:
    """
    Caso base stazionario (1 1 1 1):
    4 persone (2 producono beni, 2 producono servizi).
    Ognuno produce 4 unita/giorno del proprio bene/servizio e necessita di 1 unita/giorno
    di ciascuno dei 4 beni/servizi entro le 24, scambiando alla pari (1:1).
    """
    items = [
        ItemSpec(0, "Bene_A", ItemType.GOOD, durability=1.0, base_value=1.0, essential=True),
        ItemSpec(1, "Bene_B", ItemType.GOOD, durability=1.0, base_value=1.0, essential=True),
        ItemSpec(2, "Servizio_S1", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(3, "Servizio_S2", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
    ]
    req = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    period = {0: 24, 1: 24, 2: 24, 3: 24}
    z_map = {0: 48.0, 1: 48.0, 2: 48.0, 3: 48.0}

    agents = [
        AgentSpec(
            agent_id=0,
            name="Agente_1_BeneA",
            produced_item=0,
            production_qty=4.0,
            consumption_qty=dict(req),
            consumption_period_hours=dict(period),
            max_deprivation_hours=dict(z_map),
        ),
        AgentSpec(
            agent_id=1,
            name="Agente_2_BeneB",
            produced_item=1,
            production_qty=4.0,
            consumption_qty=dict(req),
            consumption_period_hours=dict(period),
            max_deprivation_hours=dict(z_map),
        ),
        AgentSpec(
            agent_id=2,
            name="Agente_3_ServS1",
            produced_item=2,
            production_qty=4.0,
            consumption_qty=dict(req),
            consumption_period_hours=dict(period),
            max_deprivation_hours=dict(z_map),
        ),
        AgentSpec(
            agent_id=3,
            name="Agente_4_ServS2",
            produced_item=3,
            production_qty=4.0,
            consumption_qty=dict(req),
            consumption_period_hours=dict(period),
            max_deprivation_hours=dict(z_map),
        ),
    ]

    return SimulationConfig(
        name="stationary_1111",
        seed=seed,
        num_days=num_days,
        hours_per_day=24,
        production_schedule="start_of_day",
        consumption_mode="eod_only",
        resell_goods_by_anyone=True,
        services_producer_only=True,
        services_expire_eod=True,
        allow_fractional_quantities=False,
        urgency_mode="constant",
        base_bid_increment_x0=0.0,
        enable_scarcity_predation=False,
        enable_commodity_money=False,
        central_market=True,
        network_topology="complete",
        enable_reconversion=False,
        enable_learning=False,
        enable_reputation=False,
        items=items,
        agents=agents,
    )


def preset_biological_panic(num_days: int = 20, seed: int = 42) -> SimulationConfig:
    """
    Urgenza biologica non lineare x(t) = x0 / (z - Δt)^alpha:
    scarsita di un bene vitale genera esplosione iperbolica dell'offerta, panico e predazione.
    """
    items = [
        ItemSpec(0, "Acqua_Vitale", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(1, "Cibo_Primario", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Riparo_Servizio", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(3, "Lusso_Servizio", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=False),
    ]
    agents = []
    # 1 solo produttore di Acqua con capacita stretta (6/giorno per 8 agenti!) + 2 Cibo + 3 Riparo + 2 Lusso
    specs = [
        (0, "Monopolista_Acqua", 0, 6.0, AgentStrategy.HOARDER, 2.0, 1.2),
        (1, "Prod_Cibo_1", 1, 7.0, AgentStrategy.PRODUCER, 0.0, 0.1),
        (2, "Prod_Cibo_2", 1, 7.0, AgentStrategy.PRODUCER, 0.0, 0.1),
        (3, "Prod_Riparo_1", 2, 6.0, AgentStrategy.PRODUCER, 0.0, 0.0),
        (4, "Prod_Riparo_2", 2, 6.0, AgentStrategy.PRODUCER, 0.0, 0.0),
        (5, "Prod_Riparo_3", 2, 6.0, AgentStrategy.PRODUCER, 0.0, 0.0),
        (6, "Prod_Lusso_1", 3, 8.0, AgentStrategy.PRODUCER, 0.0, 0.0),
        (7, "Accaparratore_2", 3, 8.0, AgentStrategy.HOARDER, 3.0, 1.4),
    ]
    for aid, name, p_item, p_qty, strat, hoard, markup in specs:
        agents.append(
            AgentSpec(
                agent_id=aid,
                name=name,
                produced_item=p_item,
                production_qty=p_qty,
                strategy=strat,
                hoarding_target_days=hoard,
                markup_aggression=markup,
                consumption_qty={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
                consumption_period_hours={0: 24, 1: 24, 2: 24, 3: 24},
                max_deprivation_hours={0: 28.0, 1: 72.0, 2: 96.0, 3: math.inf},
            )
        )

    return SimulationConfig(
        name="biological_panic",
        seed=seed,
        num_days=num_days,
        urgency_mode="hyperbolic",
        base_bid_increment_x0=0.08,
        urgency_alpha=1.25,
        enable_scarcity_predation=True,
        predation_markup_factor=1.8,
        enable_commodity_money=True,
        central_market=True,
        enable_reconversion=False,
        enable_learning=False,
        items=items,
        agents=agents,
    )


def preset_endogenous_money(num_days: int = 30, seed: int = 7) -> SimulationConfig:
    """
    Frattura ontologica Beni vs Servizi (senza moneta fiat):
    osserva l'emergenza spontanea di un bene durevole ad alta domanda come moneta-merce
    e l'asimmetria contrattuale dei produttori di servizi deperibili a fine giornata.
    """
    items = [
        ItemSpec(0, "Sale_Durevole", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(1, "Grano", ItemType.GOOD, shelf_life_days=15.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Legna", ItemType.GOOD, shelf_life_days=60.0, durability=1.0, base_value=1.2, essential=True),
        ItemSpec(3, "Trasporto_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(4, "Cura_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(5, "Artigianato_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=False),
    ]
    agents: List[AgentSpec] = []
    prod_map = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    for aid, p_item in enumerate(prod_map):
        is_serv = items[p_item].item_type == ItemType.SERVICE
        p_qty = 18.0 if is_serv else 14.0
        agents.append(
            AgentSpec(
                agent_id=aid,
                name=f"Ag_{aid}_{items[p_item].name[:6]}",
                produced_item=p_item,
                production_qty=p_qty,
                strategy=AgentStrategy.HOARDER if aid in (0, 2) else AgentStrategy.PRODUCER,
                hoarding_target_days=2.5 if aid in (0, 2) else 0.5,
                markup_aggression=0.6 if aid in (0, 2) else 0.1,
                consumption_qty={0: 2.0, 1: 2.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
                consumption_period_hours={0: 24, 1: 24, 2: 24, 3: 24, 4: 24, 5: 48},
                max_deprivation_hours={0: 72.0, 1: 60.0, 2: 96.0, 3: 120.0, 4: 120.0, 5: math.inf},
            )
        )

    return SimulationConfig(
        name="endogenous_money",
        seed=seed,
        num_days=num_days,
        enable_commodity_money=True,
        commodity_money_sensitivity=1.0,
        urgency_mode="hyperbolic",
        base_bid_increment_x0=0.06,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=5,
        network_param_p=0.3,
        neighbors_contacted_per_hour=4,
        enable_reconversion=False,
        enable_learning=False,
        items=items,
        agents=agents,
    )


def preset_cascade_reconversion(
    num_days: int = 35, enable_reconversion: bool = True, seed: int = 11
) -> SimulationConfig:
    """
    Collasso a cascata su grafo di dipendenze e riconversione produttiva.
    Con enable_reconversion=False la morte dell'unico produttore critico innesca l'estinzione;
    con enable_reconversion=True altri agenti apprendono a produrre il bene mancante.
    """
    items = [
        ItemSpec(0, "Energia", ItemType.GOOD, shelf_life_days=2.0, durability=1.0, base_value=2.0, essential=True, reconversion_difficulty=0.8),
        ItemSpec(1, "Cibo", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True, reconversion_difficulty=0.7),
        ItemSpec(2, "Acqua", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=1.8, essential=True, reconversion_difficulty=0.6),
        ItemSpec(3, "Manutenzione", ItemType.SERVICE, durability=0.0, base_value=1.2, essential=True, reconversion_difficulty=0.9),
        ItemSpec(4, "Intrattenimento", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=False, reconversion_difficulty=0.5),
    ]
    # Solo 1 produttore di Energia (e ha poca scorta iniziale e alta vulnerabilita su Cibo!)
    prod_list = [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4]
    agents: List[AgentSpec] = []
    for aid, p_item in enumerate(prod_list):
        # Produttore 0 ha un consumo altissimo di Cibo cosi rischia di morire se isolato
        req_cibo = 4.0 if aid == 0 else 1.0
        z_map = {0: 96.0, 1: 36.0 if aid == 0 else 72.0, 2: 72.0, 3: 96.0, 4: math.inf}
        agents.append(
            AgentSpec(
                agent_id=aid,
                name=f"Ag_{aid}_{items[p_item].name[:5]}",
                produced_item=p_item,
                production_qty=6.0 if aid == 0 else 12.0,
                consumption_qty={0: 1.0, 1: req_cibo, 2: 1.0, 3: 1.0, 4: 1.0},
                consumption_period_hours={0: 24, 1: 24, 2: 24, 3: 24, 4: 24},
                max_deprivation_hours=z_map,
                reconversion_sensitivity=1.35,
            )
        )

    return SimulationConfig(
        name="cascade_reconversion" if enable_reconversion else "cascade_collapse",
        seed=seed,
        num_days=num_days,
        urgency_mode="hyperbolic",
        base_bid_increment_x0=0.09,
        urgency_alpha=1.2,
        enable_commodity_money=True,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=4,
        network_param_p=0.2,
        neighbors_contacted_per_hour=3,
        enable_reconversion=enable_reconversion,
        reconversion_price_trigger=1.5,
        reconversion_base_hours=12,
        enable_learning=True,
        items=items,
        agents=agents,
    )


def preset_complex_full(num_days: int = 40, num_agents: int = 24, seed: int = 99) -> SimulationConfig:
    """
    Scenario complesso completo con tutte le dinamiche attive:
    rete locale, passaparola, reputazione/boicottaggi, moneta-merce endogena,
    urgenza biologica iperbolica, riconversione e strategie evolutive
    (Produttori, Accaparratori, Intermediari/Parassiti).
    """
    rng = np.random.default_rng(seed)
    items = [
        ItemSpec(0, "Acqua", ItemType.GOOD, shelf_life_days=14.0, durability=1.0, base_value=2.2, essential=True, reconversion_difficulty=0.8),
        ItemSpec(1, "Cibo", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.8, essential=True, reconversion_difficulty=0.7),
        ItemSpec(2, "Metallo_Riserva", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.5, essential=False, reconversion_difficulty=1.2),
        ItemSpec(3, "Energia", ItemType.GOOD, shelf_life_days=4.0, durability=1.0, base_value=1.6, essential=True, reconversion_difficulty=1.0),
        ItemSpec(4, "Medicina_Serv", ItemType.SERVICE, durability=0.0, base_value=2.0, essential=True, reconversion_difficulty=1.3),
        ItemSpec(5, "Logistica_Serv", ItemType.SERVICE, durability=0.0, base_value=1.2, essential=True, reconversion_difficulty=0.7),
        ItemSpec(6, "Consulenza_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=False, reconversion_difficulty=0.5),
    ]

    agents: List[AgentSpec] = []
    for aid in range(num_agents):
        r = rng.random()
        if r < 0.62:
            strat = AgentStrategy.PRODUCER
            hoard = float(rng.uniform(0.2, 1.0))
            markup = float(rng.uniform(0.0, 0.25))
            p_item = aid % len(items)
            p_qty = float(rng.integers(14, 26))
        elif r < 0.85:
            strat = AgentStrategy.HOARDER
            hoard = float(rng.uniform(2.5, 5.0))
            markup = float(rng.uniform(0.8, 1.6))
            p_item = aid % len(items)
            p_qty = float(rng.integers(12, 22))
        else:
            strat = AgentStrategy.INTERMEDIARY
            hoard = float(rng.uniform(2.0, 4.0))
            markup = float(rng.uniform(1.0, 2.0))
            # Parassita / intermediario produce pochissimo o nulla, parte con qualche bene scambiabile
            p_item = None if rng.random() < 0.5 else (aid % 4)
            p_qty = 0.0 if p_item is None else 4.0

        init_inv: Dict[int, float] = {}
        if strat == AgentStrategy.INTERMEDIARY:
            init_inv = {0: 4.0, 1: 4.0, 2: 6.0}
        elif strat == AgentStrategy.HOARDER:
            init_inv = {2: 4.0}

        cons_qty = {
            0: float(rng.choice([1.0, 2.0])),
            1: float(rng.choice([1.0, 2.0])),
            2: 0.0 if rng.random() < 0.5 else 1.0,
            3: 1.0,
            4: 1.0,
            5: 1.0,
            6: 1.0,
        }
        cons_period = {
            0: 24,
            1: 24,
            2: 168,  # Settimanale
            3: 24,
            4: 72,   # Ogni 3 giorni
            5: 24,
            6: 48,
        }
        z_map = {
            0: float(rng.uniform(54.0, 84.0)),
            1: float(rng.uniform(72.0, 120.0)),
            2: math.inf,
            3: float(rng.uniform(72.0, 144.0)),
            4: float(rng.uniform(120.0, 192.0)),
            5: float(rng.uniform(96.0, 168.0)),
            6: math.inf,
        }

        agents.append(
            AgentSpec(
                agent_id=aid,
                name=f"Ag_{aid}_{strat.value[:4]}",
                produced_item=p_item,
                production_qty=p_qty,
                strategy=strat,
                initial_inventory=init_inv,
                consumption_qty=cons_qty,
                consumption_period_hours=cons_period,
                max_deprivation_hours=z_map,
                hoarding_target_days=hoard,
                markup_aggression=markup,
                reconversion_sensitivity=float(rng.uniform(0.7, 1.5)),
            )
        )

    return SimulationConfig(
        name="complex_full",
        seed=seed,
        num_days=num_days,
        hours_per_day=24,
        production_schedule="start_of_day",
        consumption_mode="eod_only",
        resell_goods_by_anyone=True,
        services_producer_only=True,
        services_expire_eod=True,
        allow_fractional_quantities=False,
        urgency_mode="hyperbolic",
        base_bid_increment_x0=0.06,
        urgency_alpha=1.15,
        enable_scarcity_predation=True,
        enable_commodity_money=True,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=6,
        network_param_p=0.3,
        neighbors_contacted_per_hour=4,
        enable_referrals=True,
        enable_reputation=True,
        enable_reconversion=True,
        reconversion_price_trigger=2.6,
        reconversion_base_hours=24,
        enable_learning=True,
        learning_interval_days=4,
        items=items,
        agents=agents,
    )


def build_parametric_scenario(
    num_agents: int = 8,
    num_goods: int = 2,
    num_services: int = 2,
    production_qty: float = 8.0,
    requirement_qty: float = 1.0,
    deprivation_hours_z: float = 72.0,
    consumption_period_hours: int = 24,
    good_shelf_life_days: float = math.inf,
    num_days: int = 20,
    central_market: bool = False,
    urgency_mode: str = "hyperbolic",
    hoarder_share: float = 0.0,
    intermediary_share: float = 0.0,
    seed: int = 42,
    **config_overrides,
) -> SimulationConfig:
    """Generatore rapido completamente parametrico per costruire qualsiasi scala da 1 a N agenti."""
    rng = np.random.default_rng(seed)
    items: List[ItemSpec] = []
    for g in range(num_goods):
        items.append(
            ItemSpec(
                g,
                f"Bene_{g+1}",
                ItemType.GOOD,
                shelf_life_days=float(good_shelf_life_days),
                durability=1.0,
                base_value=1.0,
                essential=True,
            )
        )
    for s in range(num_services):
        idx = num_goods + s
        items.append(ItemSpec(idx, f"Servizio_{s+1}", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True))

    total_items = len(items)
    req = {k: float(requirement_qty) for k in range(total_items)}
    per = {k: max(1, int(consumption_period_hours)) for k in range(total_items)}
    z_map = {k: float(deprivation_hours_z) for k in range(total_items)}

    h_share = float(np.clip(hoarder_share, 0.0, 1.0))
    i_share = float(np.clip(intermediary_share, 0.0, max(0.0, 1.0 - h_share)))
    n_hoard = int(round(num_agents * h_share))
    n_inter = int(round(num_agents * i_share))

    agents: List[AgentSpec] = []
    for aid in range(num_agents):
        p_item: int | None = aid % total_items
        p_qty = float(production_qty)
        init_inv: Dict[int, float] = {}
        hoard_t = 0.0
        markup = 0.0
        strat = AgentStrategy.PRODUCER

        if aid >= num_agents - n_inter:
            strat = AgentStrategy.INTERMEDIARY
            hoard_t = 3.0
            markup = 1.2
            p_item = None if num_goods > 0 and rng.random() < 0.5 else p_item
            p_qty = 0.0 if p_item is None else max(1.0, round(production_qty * 0.25))
            if num_goods > 0:
                init_inv = {0: max(2.0, requirement_qty * 3.0)}
        elif aid >= num_agents - n_inter - n_hoard:
            strat = AgentStrategy.HOARDER
            hoard_t = 3.5
            markup = 1.0

        agents.append(
            AgentSpec(
                agent_id=aid,
                name=f"Agente_{aid+1}_{strat.value[:4]}",
                produced_item=p_item,
                production_qty=p_qty,
                strategy=strat,
                initial_inventory=init_inv,
                consumption_qty=dict(req),
                consumption_period_hours=dict(per),
                max_deprivation_hours=dict(z_map),
                hoarding_target_days=hoard_t,
                markup_aggression=markup,
            )
        )

    return SimulationConfig(
        name=f"custom_{num_agents}ag_{num_goods}g_{num_services}s",
        seed=seed,
        num_days=num_days,
        central_market=central_market,
        urgency_mode=urgency_mode,
        items=items,
        agents=agents,
        **config_overrides,
    )


PRESETS = {
    "stationary_1111": preset_stationary_1111,
    "biological_panic": preset_biological_panic,
    "endogenous_money": preset_endogenous_money,
    "cascade_reconversion": lambda num_days=35, seed=11: preset_cascade_reconversion(num_days, True, seed),
    "cascade_collapse": lambda num_days=35, seed=11: preset_cascade_reconversion(num_days, False, seed),
    "complex_full": preset_complex_full,
}
