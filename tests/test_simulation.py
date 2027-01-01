"""Test unitari e di integrazione per il simulatore economico."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from sim_econ.config import SimulationConfig
from sim_econ.engine import SimulationEngine
from sim_econ.exporters import export_csv_json, export_matlab_bundle
from sim_econ.models import AgentSpec, AgentStrategy, ItemSpec, ItemType
from sim_econ.plotting import generate_all_plots, generate_all_svg_charts
from sim_econ.presets import (
    build_parametric_scenario,
    preset_biological_panic,
    preset_cascade_reconversion,
    preset_complex_full,
    preset_endogenous_money,
    preset_stationary_1111,
)
from sim_econ.pricing import compute_urgency_rate, tradable_surplus


class TestEconomicSimulator(unittest.TestCase):
    def test_stationary_1111_equilibrium(self) -> None:
        cfg = preset_stationary_1111(num_days=10, seed=42)
        hist = SimulationEngine(cfg).run()

        self.assertEqual(int(hist.alive_count[-1]), 4)
        self.assertEqual(len(hist.deaths), 0)
        # 4 agenti -> C(4,2) = 6 scambi al giorno per 10 giorni = 60 scambi totali
        self.assertEqual(len(hist.trades), 60)
        # Alla fine di ogni giornata (ora 23), tutti hanno consumato e nessun surplus resta
        eod_indices = np.arange(23, cfg.total_steps, 24)
        self.assertTrue(np.allclose(hist.total_available_by_item[eod_indices], 0.0))
        self.assertTrue(np.allclose(hist.total_accumulated_by_item[eod_indices], 0.0))
        self.assertTrue(np.allclose(hist.deprivation_hours, 0.0))

    def test_service_perishability_and_resale_asymmetry(self) -> None:
        items = [
            ItemSpec(0, "Oro", ItemType.GOOD, durability=1.0, base_value=1.0),
            ItemSpec(1, "Taglio", ItemType.SERVICE, durability=0.0, base_value=1.0),
        ]
        # Agente 0 produce Oro (10/g), Agente 1 produce Taglio (10/g), fabbisogno 1 ciascuno
        agents = [
            AgentSpec(0, "Minatore", 0, 10.0, consumption_qty={0: 1.0, 1: 1.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 72.0, 1: 72.0}),
            AgentSpec(1, "Barbiere", 1, 10.0, consumption_qty={0: 1.0, 1: 1.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 72.0, 1: 72.0}),
        ]
        cfg = SimulationConfig(
            name="asymmetry_test",
            num_days=3,
            enable_commodity_money=True,
            central_market=True,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        eng = SimulationEngine(cfg)
        hist = eng.run()

        # A fine giornata i servizi devono azzerarsi (0), mentre il bene durevole si accumula (> 0)
        eod = np.arange(23, cfg.total_steps, 24)
        self.assertTrue(np.allclose(hist.total_available_by_item[eod, 1], 0.0))
        self.assertGreater(float(hist.total_available_by_item[eod[-1], 0]), 0.0)

        # Il Minatore non puo rivendere il servizio Taglio (solo produttore), ma il Barbiere puo rivendere Oro
        eng.states[0].inventory[1] = 5.0
        self.assertEqual(tradable_surplus(eng.states[0], items[1], cfg), 0.0)
        eng.states[1].inventory[0] = 5.0
        self.assertGreater(tradable_surplus(eng.states[1], items[0], cfg), 0.0)

    def test_hyperbolic_urgency_and_deprivation_death(self) -> None:
        cfg = SimulationConfig(urgency_mode="hyperbolic", base_bid_increment_x0=0.05, urgency_alpha=1.2, urgency_epsilon=0.5)
        r_safe = compute_urgency_rate(48.0, 0.0, cfg)
        r_mid = compute_urgency_rate(48.0, 40.0, cfg)
        r_panic = compute_urgency_rate(48.0, 47.0, cfg)
        self.assertLess(r_safe, r_mid)
        self.assertLess(r_mid, r_panic)

        # Agente isolato senza produttore del bene vitale muore esattamente a z ore
        items = [ItemSpec(0, "Acqua", ItemType.GOOD, durability=1.0, base_value=1.0, essential=True)]
        agents = [
            AgentSpec(0, "Solo", None, 0.0, consumption_qty={0: 1.0}, consumption_period_hours={0: 24}, max_deprivation_hours={0: 10.0})
        ]
        cfg_die = SimulationConfig(name="death_test", num_days=2, enable_reconversion=False, enable_learning=False, items=items, agents=agents)
        hist = SimulationEngine(cfg_die).run()
        self.assertEqual(int(hist.alive_count[-1]), 0)
        self.assertEqual(len(hist.deaths), 1)
        self.assertEqual(hist.deaths[0].step, 9)  # 10 ore di privazione: step 0..9

    def test_variable_ratio_barter(self) -> None:
        # 123 A vs 72 B-scale ratio: verifichiamo scambi multi-unita con rapporto != 1
        items = [
            ItemSpec(0, "Bene_A", ItemType.GOOD, durability=1.0, base_value=1.0),
            ItemSpec(1, "Serv_B", ItemType.SERVICE, durability=0.0, base_value=1.7),
        ]
        agents = [
            AgentSpec(0, "ProdA", 0, 200.0, consumption_qty={0: 20.0, 1: 40.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 72.0, 1: 72.0}),
            AgentSpec(1, "ProdB", 1, 120.0, consumption_qty={0: 80.0, 1: 10.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 72.0, 1: 72.0}),
        ]
        cfg = SimulationConfig(
            name="var_ratio",
            num_days=3,
            central_market=True,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        hist = SimulationEngine(cfg).run()
        self.assertGreater(len(hist.trades), 0)
        self.assertTrue(any(abs(tr.exchange_ratio - 1.0) > 0.1 for tr in hist.trades))

    def test_complex_presets_plots_and_matlab_export(self) -> None:
        for fn in (preset_biological_panic, preset_endogenous_money, preset_cascade_reconversion, preset_complex_full):
            cfg = fn(num_days=6)
            hist = SimulationEngine(cfg).run()
            self.assertEqual(hist.steps.size, 6 * 24)

        cfg_custom = build_parametric_scenario(num_agents=10, num_goods=2, num_services=2, num_days=5)
        round_trip = SimulationConfig.from_dict(cfg_custom.to_dict())
        self.assertEqual(len(round_trip.agents), 10)
        hist = SimulationEngine(round_trip).run()

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plot_files = generate_all_plots(hist, round_trip, out)
            svg_files = generate_all_svg_charts(hist, round_trip, out / "svg_fallback")
            csv_files = export_csv_json(hist, round_trip, out)
            ml_files = export_matlab_bundle(hist, round_trip, out)

            self.assertGreaterEqual(len(plot_files), 8)
            self.assertGreaterEqual(len(svg_files), 5)
            for pf in plot_files + svg_files:
                self.assertTrue(pf.exists() and pf.stat().st_size > 200, f"File mancante o vuoto: {pf}")
            self.assertTrue(any(p.name == "dashboard.html" for p in plot_files))
            self.assertTrue(any(p.name == "items_timeseries.csv" for p in csv_files))
            self.assertTrue(any(p.name == "load_and_plot_sim.m" for p in ml_files))
            self.assertTrue(any(p.name == "run_abm_model.m" for p in ml_files))

    def test_hoarder_withholding_rl_and_strategy_shares(self) -> None:
        cfg = build_parametric_scenario(
            num_agents=12,
            num_goods=3,
            num_services=2,
            production_qty=10.0,
            requirement_qty=1.0,
            deprivation_hours_z=72.0,
            consumption_period_hours=24,
            num_days=8,
            hoarder_share=0.25,
            intermediary_share=0.17,
            learning_mode="rl",
            learning_interval_days=2,
            hoarder_withhold_in_peace=True,
        )
        strats = [a.strategy for a in cfg.agents]
        self.assertIn(AgentStrategy.HOARDER, strats)
        self.assertIn(AgentStrategy.INTERMEDIARY, strats)
        self.assertIn(AgentStrategy.PRODUCER, strats)
        hist = SimulationEngine(cfg).run()
        self.assertEqual(hist.steps.size, 8 * 24)

    def test_individual_capability_toggles(self) -> None:
        items = [ItemSpec(0, "Acqua", ItemType.GOOD, durability=1.0, base_value=2.0, essential=True)]
        agents = [
            AgentSpec(0, "Solo", None, 0.0, consumption_qty={0: 1.0}, consumption_period_hours={0: 24}, max_deprivation_hours={0: 5.0})
        ]
        # Con enable_bid_escalation=False e enable_deprivation_death=False:
        # le offerte non salgono e l'agente non muore anche oltre z ore
        cfg = SimulationConfig(
            name="toggles_off",
            num_days=2,
            enable_bid_escalation=False,
            enable_bid_relaxation=False,
            enable_deprivation_death=False,
            enable_service_eod_discount=False,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        hist = SimulationEngine(cfg).run()
        self.assertEqual(int(hist.alive_count[-1]), 1)
        self.assertEqual(len(hist.deaths), 0)
        self.assertTrue(np.allclose(hist.bid_values[:, 0, 0], 2.0))

    def test_goods_variable_shelf_life_fifo_and_infinite(self) -> None:
        # Bene 0 dura 2 giorni, Bene 1 dura infinito; entrambi prodotti una sola volta al giorno 0 (scorta iniziale)
        items = [
            ItemSpec(0, "Latte_2gg", ItemType.GOOD, shelf_life_days=2.0, durability=1.0, base_value=1.0),
            ItemSpec(1, "Oro_Inf", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=1.0),
        ]
        agents = [
            AgentSpec(
                0,
                "Custode",
                None,
                0.0,
                initial_inventory={0: 10.0, 1: 10.0},
                consumption_qty={0: 1.0, 1: 1.0},
                consumption_period_hours={0: 24, 1: 24},
                max_deprivation_hours={0: math.inf, 1: math.inf},
            )
        ]
        cfg = SimulationConfig(
            name="shelf_life_test",
            num_days=3,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        hist = SimulationEngine(cfg).run()
        # Giorno 0 fine (step 23): consumati 1+1 -> restano 9 Latte (eta 1 < 2, sopravvive) e 9 Oro
        self.assertAlmostEqual(float(hist.total_available_by_item[23, 0]), 9.0)
        self.assertAlmostEqual(float(hist.total_available_by_item[23, 1]), 9.0)
        # Giorno 1 fine (step 47): consumato 1 Latte -> restano 8 che compiono 2 giorni (>=2) -> SCADONO a 0!
        # Oro invece scende solo di 1 -> restano 8
        self.assertAlmostEqual(float(hist.total_available_by_item[47, 0]), 0.0)
        self.assertAlmostEqual(float(hist.total_available_by_item[47, 1]), 8.0)

    def test_altruism_redistribution_and_essentials_only_escalation(self) -> None:
        # 1) Altruismo salva agente in crisi + essenziali only escalation
        items = [
            ItemSpec(0, "Cibo_Ess", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=True),
            ItemSpec(1, "Vino_Lux", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=False),
        ]
        agents = [
            AgentSpec(0, "Donatore", 0, 5.0, initial_inventory={0: 20.0}, consumption_qty={0: 1.0, 1: 0.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 24.0, 1: math.inf}),
            AgentSpec(1, "Bisognoso", None, 0.0, initial_inventory={}, consumption_qty={0: 1.0, 1: 1.0}, consumption_period_hours={0: 24, 1: 24}, max_deprivation_hours={0: 12.0, 1: math.inf}),
        ]
        cfg = SimulationConfig(
            name="altruism_test",
            num_days=2,
            central_market=True,
            enable_altruism=True,
            altruism_gift_fraction=0.5,
            enable_wealth_redistribution=True,
            redistribution_rate=0.25,
            redistribution_interval_days=1,
            enable_bid_escalation=True,
            bid_escalation_essentials_only=True,
            enable_ask_price_adaptation=False,
            enable_hoarding_purchases=False,
            enable_intermediary_arbitrage=False,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        hist = SimulationEngine(cfg).run()
        self.assertGreater(hist.total_aid_gifts, 0)
        self.assertGreater(hist.total_redistributed_units, 0.0)
        # Bisognoso sopravvive grazie ad aiuto/ridistribuzione e non scala l'offerta sul bene non essenziale (Vino_Lux)
        self.assertEqual(int(hist.alive_count[-1]), 2)
        self.assertTrue(np.allclose(hist.bid_values[:, 1, 1], 1.0))

    def test_rebellion_stress_and_expropriation(self) -> None:
        items = [ItemSpec(0, "Cibo", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=True)]
        agents = [
            AgentSpec(0, "Ricco_Hoarder", 0, 10.0, strategy=AgentStrategy.HOARDER, initial_inventory={0: 30.0}, consumption_qty={0: 1.0}, consumption_period_hours={0: 24}, max_deprivation_hours={0: 48.0}, hoarding_target_days=5.0, markup_aggression=1.5, rebellion_propensity=0.0),
            AgentSpec(1, "Ribelle_Povero", None, 0.0, initial_inventory={}, consumption_qty={0: 1.0}, consumption_period_hours={0: 24}, max_deprivation_hours={0: 18.0}, rebellion_propensity=0.95),
        ]
        cfg_reb = SimulationConfig(
            name="rebellion_on",
            num_days=3,
            central_market=True,
            enable_rebellion=True,
            rebellion_stress_threshold=0.45,
            rebellion_seize_fraction=0.40,
            rebellion_inequality_weight=0.50,
            rebellion_cooldown_hours=6,
            enable_reconversion=False,
            enable_learning=False,
            items=items,
            agents=agents,
        )
        hist_reb = SimulationEngine(cfg_reb).run()
        self.assertGreater(hist_reb.total_rebellions, 0)
        self.assertGreater(hist_reb.total_expropriated_units, 0.0)
        self.assertEqual(int(hist_reb.alive_count[-1]), 2)

        # Con propensione=0 l'agente non si ribella anche con enable_rebellion=True
        cfg_pac = SimulationConfig.from_dict(cfg_reb.to_dict())
        cfg_pac.agents[1].rebellion_propensity = 0.0
        hist_pac = SimulationEngine(cfg_pac).run()
        self.assertEqual(hist_pac.total_rebellions, 0)

    def test_undefined_gini_and_hhi_return_nan(self) -> None:
        from sim_econ.metrics import compute_gini, summarize_history

        self.assertTrue(math.isnan(compute_gini(np.array([]))))
        self.assertTrue(math.isnan(compute_gini(np.array([0.0, 0.0, 0.0]))))
        self.assertAlmostEqual(compute_gini(np.array([10.0, 10.0])), 0.0, places=9)

        # Stationary 1:1 barter has zero non-consumption payments -> HHI must be NaN
        cfg = SimulationConfig(
            name="nan_hhi_check",
            num_days=2,
            central_market=True,
            enable_reconversion=False,
            enable_learning=False,
            items=[
                ItemSpec(0, "Bene_A", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=True),
                ItemSpec(1, "Bene_B", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=True),
            ],
            agents=[
                AgentSpec(0, "P0", 0, 2.0, initial_inventory={0: 2.0, 1: 1.0}, consumption_qty={0: 1.0, 1: 1.0}, consumption_period_hours={0: 24, 1: 24}),
                AgentSpec(1, "P1", 1, 2.0, initial_inventory={0: 1.0, 1: 2.0}, consumption_qty={0: 1.0, 1: 1.0}, consumption_period_hours={0: 24, 1: 24}),
            ],
        )
        sm = summarize_history(SimulationEngine(cfg).run())
        self.assertEqual(sm["monetary_acceptance_trades"], 0)
        self.assertTrue(math.isnan(sm["monetary_hhi"]))
        self.assertTrue(math.isnan(sm["monetary_persistence_pct"]))

    def test_monetary_persistence_no_lookahead_bias(self) -> None:
        from sim_econ.metrics import summarize_history
        from sim_econ.models import SimulationHistory, TradeRecord

        n_steps = 48  # 2 days -> half_day = 1
        hist = SimulationHistory(
            steps=np.arange(n_steps),
            days=np.array([s // 24 for s in range(n_steps)]),
            hours=np.array([s % 24 for s in range(n_steps)]),
            item_names=["GoodA", "GoodB"],
            item_types=["good", "good"],
            agent_names=["A0", "A1"],
            available_inventory=np.zeros((n_steps, 2, 2)),
            accumulated_surplus=np.zeros((n_steps, 2, 2)),
            desire_level=np.zeros((n_steps, 2, 2)),
            bid_values=np.ones((n_steps, 2, 2)),
            urgency_rate=np.zeros((n_steps, 2, 2)),
            deprivation_hours=np.zeros((n_steps, 2, 2)),
            total_available_by_item=np.zeros((n_steps, 2)),
            total_accumulated_by_item=np.zeros((n_steps, 2)),
            mean_desire_by_item=np.zeros((n_steps, 2)),
            max_desire_by_item=np.zeros((n_steps, 2)),
            mean_price_index_by_item=np.ones((n_steps, 2)),
            commodity_money_score=np.zeros((n_steps, 2)),
            active_producers_by_item=np.ones((n_steps, 2), dtype=int),
            alive_mask=np.ones((n_steps, 2), dtype=bool),
            agent_wealth_value=np.ones((n_steps, 2)),
            agent_strategy_code=np.zeros((n_steps, 2), dtype=int),
            agent_produced_item=np.array([[0, 1]] * n_steps, dtype=int),
            alive_count=np.full(n_steps, 2, dtype=int),
            trades_per_step=np.zeros(n_steps, dtype=int),
            gini_wealth=np.zeros(n_steps),
            trades=[
                # First half (day 0): GoodA (item 0) dominates
                TradeRecord(step=1, day=0, hour=1, buyer_id=0, seller_id=1, item_bought=1, qty_bought=1.0, item_paid=0, qty_paid=1.0, exchange_ratio=1.0, buyer_crisis=False, gouging_ratio=1.0, is_indirect_resale=False, seller_satiated_on_payment=True),
                # Second half (day 1): GoodB (item 1) dominates with 2 trades -> overall dominant is GoodB, but first-half dominant GoodA has 0% persistence
                TradeRecord(step=25, day=1, hour=1, buyer_id=0, seller_id=1, item_bought=0, qty_bought=1.0, item_paid=1, qty_paid=1.0, exchange_ratio=1.0, buyer_crisis=False, gouging_ratio=1.0, is_indirect_resale=False, seller_satiated_on_payment=True),
                TradeRecord(step=26, day=1, hour=2, buyer_id=0, seller_id=1, item_bought=0, qty_bought=1.0, item_paid=1, qty_paid=1.0, exchange_ratio=1.0, buyer_crisis=False, gouging_ratio=1.0, is_indirect_resale=False, seller_satiated_on_payment=True),
            ],
        )
        sm = summarize_history(hist)
        self.assertEqual(sm["monetary_dominant_good"], "GoodB")
        self.assertAlmostEqual(sm["monetary_persistence_pct"], 0.0, places=6)

    def test_economic_invariants(self) -> None:
        from sim_econ.presets import build_parametric_scenario

        cfg = build_parametric_scenario(
            num_agents=15,
            num_days=8,
            seed=100,
            resell_goods_by_anyone=True,
            enable_commodity_money=True,
            enable_service_eod_discount=True,
        )
        cfg.record_agent_item_tensors = True
        eng = SimulationEngine(cfg)
        hist = eng.run()

        # 1. Non-negative inventories across all steps, agents, and items
        self.assertTrue(np.all(hist.available_inventory >= -1e-9))

        # 2. No trades executed by dead buyers or dead sellers, and strictly positive quantities
        for tr in hist.trades:
            self.assertTrue(bool(hist.alive_mask[tr.step, tr.buyer_id]))
            self.assertTrue(bool(hist.alive_mask[tr.step, tr.seller_id]))
            self.assertGreater(tr.qty_bought, 0.0)
            self.assertGreater(tr.qty_paid, 0.0)

        # 3. Services expire at end of every day (hour == 23)
        service_ids = [it.item_id for it in cfg.items if it.item_type == ItemType.SERVICE]
        eod_steps = [s for s in range(cfg.total_steps) if s % cfg.hours_per_day == (cfg.hours_per_day - 1)]
        for s in eod_steps:
            for sid in service_ids:
                self.assertTrue(np.allclose(hist.available_inventory[s, :, sid], 0.0, atol=1e-9))

        # 4. Any deceased agent reached its deprivation deadline on at least one essential item
        for st in eng.states:
            if not st.alive:
                exceeded = any(
                    st.deprivation_hours[iid] >= z - 1e-9
                    for iid, z in st.spec.max_deprivation_hours.items()
                    if math.isfinite(z)
                )
                self.assertTrue(exceeded)

    def test_deprivation_deadline_hours_71_72_73(self) -> None:
        # Deterministic check of update-before-death order for z = 72h
        for arrival_step, expect_alive in ((70, True), (71, True), (72, False)):
            cfg = SimulationConfig(
                name=f"deadline_{arrival_step}",
                num_days=4,
                central_market=True,
                enable_reconversion=False,
                enable_learning=False,
                enable_altruism=False,
                items=[ItemSpec(0, "Food", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.0, essential=True)],
                agents=[
                    AgentSpec(
                        0,
                        "TestAgent",
                        None,
                        0.0,
                        initial_inventory={},
                        consumption_qty={0: 1.0},
                        consumption_period_hours={0: 24},
                        max_deprivation_hours={0: 72.0},
                    )
                ],
            )
            eng = SimulationEngine(cfg)

            def _inject(s: int, e: SimulationEngine, target: int = arrival_step) -> None:
                if s == target and e.states[0].alive:
                    e.states[0].add_stock(0, 1.0, 0.0)

            eng.run(step_hook=_inject)
            self.assertEqual(eng.states[0].alive, expect_alive, f"Failed for arrival_step={arrival_step}")

    def test_bargaining_integer_pair_matches_bruteforce(self) -> None:
        from sim_econ.models import AgentState
        from sim_econ.pricing import negotiate_barter_trade

        items = [
            ItemSpec(0, "A", ItemType.GOOD, shelf_life_days=math.inf, base_value=1.5, essential=True),
            ItemSpec(1, "B", ItemType.GOOD, shelf_life_days=math.inf, base_value=2.0, essential=True),
        ]
        cfg = SimulationConfig(name="bf_check", num_days=1, allow_fractional_quantities=False, items=items, agents=[])
        buyer_spec = AgentSpec(0, "Buyer", 1, 5.0, consumption_qty={0: 1.0}, consumption_period_hours={0: 24}, max_deprivation_hours={0: 72.0})
        seller_spec = AgentSpec(1, "Seller", 0, 5.0, consumption_qty={1: 1.0}, consumption_period_hours={1: 24}, max_deprivation_hours={1: 72.0})
        buyer = AgentState(spec=buyer_spec, inventory=np.array([0.0, 5.0]), consumed_in_period=np.zeros(2), deprivation_hours=np.array([10.0, 0.0]), bid_values=np.array([3.0, 2.0]), ask_values=np.array([1.5, 2.0]), urgency_rates=np.zeros(2), desire_levels=np.zeros(2))
        seller = AgentState(spec=seller_spec, inventory=np.array([4.0, 0.0]), consumed_in_period=np.zeros(2), deprivation_hours=np.array([0.0, 10.0]), bid_values=np.array([1.5, 2.5]), ask_values=np.array([1.5, 2.0]), urgency_rates=np.zeros(2), desire_levels=np.zeros(2))

        terms = negotiate_barter_trade(buyer, seller, items[0], items[1], 2.0, 12, 1.0, cfg, np.zeros(2))
        self.assertIsNotNone(terms)
        qk, qm, _, _ = terms
        # Exhaustive brute-force check over all feasible integer pairs (tk <= 2, tm <= 4)
        # satisfying 0.95 * tk * r_min <= tm <= 1.05 * tk * r_max
        r_min = 1.5 / 2.5
        r_max = 3.0 / 2.0
        feasible = [
            (tk, tm)
            for tk in range(1, 3)
            for tm in range(1, 5)
            if math.ceil(tk * r_min * 0.95 - 1e-9) <= tm <= math.floor(tk * r_max * 1.05 + 1e-9)
        ]
        self.assertIn((int(qk), int(qm)), feasible)
        self.assertEqual(int(qk), max(tk for tk, _ in feasible))


if __name__ == "__main__":
    unittest.main()
