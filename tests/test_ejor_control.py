"""Unit tests for the EJOR sim_control layer (disturbances, controllers, metrics)."""

import unittest
import numpy as np

from sim_control import (
    ControlStepTracker,
    DisturbanceSchedule,
    LinkFailure,
    NodeOutage,
    SupplyShock,
    build_ejor_scenario,
    run_ejor_trial,
)
from sim_econ.engine import SimulationEngine


class TestEjorControlLayer(unittest.TestCase):
    def test_supply_shock_scarcity_and_tech_upgrade(self) -> None:
        cfg = build_ejor_scenario("decentralized_reactive", seed=101, num_agents=15, num_days=6)
        eng = SimulationEngine(cfg)
        base_qty = eng.states[0].current_production_qty

        # Pulse famine on item 0 from step 24 to 48, then tech upgrade on item 1 at step 72
        famine = SupplyShock(start_step=24, end_step=48, item_ids=[0], factor=0.5)
        upgrade = SupplyShock(start_step=72, item_ids=[1], factor=2.0)
        sched = DisturbanceSchedule([famine, upgrade])
        tracker = ControlStepTracker(cfg.total_steps)
        eng.run(step_hook=sched, post_step_hook=tracker)

        # Verify item 0 restored after end_step and item 1 doubled permanently
        for st in eng.states:
            eff_qty = st.current_production_qty * st.production_shock_factor
            if st.current_produced_item == 0:
                self.assertAlmostEqual(eff_qty, 10.0)
            if st.current_produced_item == 1:
                self.assertAlmostEqual(eff_qty, 20.0)

    def test_link_failure_and_node_outage(self) -> None:
        cfg = build_ejor_scenario("decentralized_adaptive", seed=102, num_agents=20, num_days=6)
        eng = SimulationEngine(cfg)
        init_edges = sum(len(n) for n in eng.network._adj_lists) // 2

        lf = LinkFailure(trigger_step=24, drop_fraction=0.25, rng_seed=7)
        no = NodeOutage(trigger_step=48, fraction=0.10, rng_seed=8, kill_nodes=False)
        eng.run(step_hook=DisturbanceSchedule([lf, no]))

        self.assertGreater(lf.removed_edges, 0)
        self.assertGreaterEqual(lf.removed_edges, round(init_edges * 0.25))
        self.assertGreaterEqual(no.affected_nodes, 1)

    def test_all_four_architectures_run_and_report_metrics(self) -> None:
        for arch in ("decentralized_reactive", "decentralized_adaptive", "decentralized_feedback", "centralized_benchmark"):
            res = run_ejor_trial(
                architecture=arch,
                seed=103,
                num_agents=15,
                num_days=8,
                disturbances=[SupplyShock(start_step=48, end_step=96, item_ids=[0, 1], factor=0.5)],
                shock_step=48,
            )
            self.assertIn("survival_final_pct", res)
            self.assertIn("mean_consensus_cv", res)
            self.assertIn("total_comm_messages", res)
            self.assertGreater(res["total_comm_messages"], 0)

    def test_supply_shock_does_not_overwrite_reconverted_item_capacity(self) -> None:
        cfg = build_ejor_scenario("decentralized_adaptive", seed=100, num_agents=10, num_days=2, production_qty=6.5)
        eng = SimulationEngine(cfg)
        shock = SupplyShock(start_step=5, end_step=15, item_ids=[0, 1], factor=0.25)
        shock.apply_if_due(5, eng)

        # 1. Agent switching from shocked item 0 to non-shocked item 2 keeps unperturbed nominal qty
        st0 = next(st for st in eng.states if st.current_produced_item == 0)
        self.assertAlmostEqual(st0.current_production_qty, 6.5)
        self.assertAlmostEqual(st0.production_shock_factor, 0.25)

        old_v = eng.items[0].base_value
        new_v = eng.items[2].base_value
        st0.current_produced_item = 2
        st0.current_production_qty = float(max(1, int(round(st0.current_production_qty * (old_v / new_v)))))
        shock.apply_if_due(6, eng)
        self.assertAlmostEqual(st0.current_production_qty, 5.0)
        self.assertAlmostEqual(st0.production_shock_factor, 1.0)

        # 2. Repeated reconversion back to shocked item 0 during pulse, then back to 2, then after end_step
        st0.current_produced_item = 0
        st0.current_production_qty = float(max(1, int(round(st0.current_production_qty * (new_v / old_v)))))
        shock.apply_if_due(7, eng)
        self.assertAlmostEqual(st0.production_shock_factor, 0.25)
        self.assertAlmostEqual(st0.current_production_qty, 7.0)

        shock.apply_if_due(15, eng)
        self.assertAlmostEqual(st0.production_shock_factor, 1.0)
        self.assertAlmostEqual(st0.current_production_qty, 7.0)

        # 3. Permanent Tech_Disruption applies to item 2 adopters and does not leak on exit
        tech = SupplyShock(start_step=20, end_step=None, item_ids=[2], factor=3.0)
        st2 = next(st for st in eng.states if st.current_produced_item == 2)
        base2 = st2.current_production_qty
        tech.apply_if_due(20, eng)
        self.assertAlmostEqual(st2.production_shock_factor, 3.0)
        self.assertAlmostEqual(st2.current_production_qty, base2)
        # Switch st2 to item 0 -> multiplier cleared, nominal qty computed from base2
        st2.current_produced_item = 0
        st2.current_production_qty = float(max(1, int(round(base2 * (new_v / old_v)))))
        tech.apply_if_due(21, eng)
        self.assertAlmostEqual(st2.production_shock_factor, 1.0)

        # 4. Reject non-positive SupplyShock factor
        with self.assertRaises(ValueError):
            SupplyShock(start_step=5, end_step=10, item_ids=[0], factor=0.0)

    def test_same_step_shock_and_controller_reconversion_hook_order(self) -> None:
        from sim_control.feedback_controller import DistributedFeedbackController

        cfg = build_ejor_scenario("decentralized_feedback", seed=100, num_agents=15, num_days=1, production_qty=6.5)
        cfg.production_schedule = "start_of_day"
        eng = SimulationEngine(cfg)
        shock = SupplyShock(start_step=0, end_step=24, item_ids=[0, 1], factor=0.25)
        sched = DisturbanceSchedule([shock])
        fb = DistributedFeedbackController(
            target_degree=4,
            urgency_trigger=0.1,
            self_urgency_max=1.0,
            min_local_surplus=0.0,
            max_target_stock=1e6,
            switch_prob=1.0,
            anti_herding=False,
        )

        # Force agent st0 (producing item 0) to switch to non-shocked item 2 at step 0
        st0 = next(st for st in eng.states if st.current_produced_item == 0)
        aid = st0.spec.agent_id
        for nid in eng.network._adj_lists[aid]:
            eng.states[nid].deprivation_hours[2] = 50.0
            eng.states[nid].deprivation_hours[0] = 0.0
        st0.deprivation_hours[2] = 50.0
        st0.deprivation_hours[0] = 0.0
        st0.inventory[2] = 0.0

        def _aligned_hook(s: int, e: SimulationEngine) -> None:
            sched(s, e)
            fb(s, e)
            sched(s, e)

        _aligned_hook(0, eng)
        self.assertGreaterEqual(fb.switch_count, 1)
        self.assertEqual(st0.current_produced_item, 2)
        self.assertAlmostEqual(st0.production_shock_factor, 1.0)
        before_prod = st0.total_produced
        eng._produce_step(0, 0)
        # Same-step production of item 2 must use unperturbed capacity (5.0), NOT 0.25 * 5.0
        self.assertAlmostEqual(st0.total_produced - before_prod, 5.0)

    def test_controller_update_order_sensitivity(self) -> None:
        from sim_control.feedback_controller import DistributedFeedbackController

        # Compare fixed forward vs reverse order on identical initial Famine states
        outcomes = {}
        for mode in ("forward", "reverse"):
            cfg = build_ejor_scenario("decentralized_feedback", seed=100, num_agents=30, num_days=10, production_qty=6.5)
            eng = SimulationEngine(cfg)
            fb = DistributedFeedbackController(target_degree=4)
            sched = DisturbanceSchedule([SupplyShock(start_step=48, end_step=96, item_ids=[0, 1], factor=0.25)])

            def _ordered_hook(s: int, e: SimulationEngine, m: str = mode) -> None:
                sched(s, e)
                if m == "reverse":
                    fb(s, e, agent_order=list(reversed(range(len(e.states)))))
                else:
                    fb(s, e)
                sched(s, e)

            hist = eng.run(step_hook=_ordered_hook)
            outcomes[mode] = (int(hist.alive_count[-1]), fb.switch_count, fb.heal_count)

        # Both orderings must remain viable and preserve bounded healing/switching behavior
        for mode, (alive, sw, hl) in outcomes.items():
            self.assertGreaterEqual(alive, 20, f"Low survival under {mode} order")
            self.assertGreaterEqual(hl, 1)

    def test_node_outage_cancels_in_progress_reconversion(self) -> None:
        from sim_econ.reconversion import step_reconversion

        cfg = build_ejor_scenario("decentralized_adaptive", seed=105, num_agents=10, num_days=2, production_qty=6.5)
        eng = SimulationEngine(cfg)
        st0 = eng.states[0]
        st0.reconversion_target = 2
        st0.reconversion_remaining_hours = 2

        no = NodeOutage(trigger_step=1, fraction=1.0, rng_seed=1, kill_nodes=False)
        no.apply_if_due(1, eng)
        self.assertEqual(st0.current_production_qty, 0.0)
        self.assertIsNone(st0.reconversion_target)
        self.assertEqual(st0.reconversion_remaining_hours, 0)

        # Even if a reconversion were somehow left pending after capacity=0, completing it must keep qty=0
        st0.reconversion_target = 2
        st0.reconversion_remaining_hours = 1
        step_reconversion(2, eng.states, eng.items, eng.network, cfg)
        self.assertEqual(st0.current_production_qty, 0.0)
        self.assertIsNone(st0.reconversion_target)

    def test_node_outage_updates_active_producer_count_and_blocks_reconversion(self) -> None:
        from sim_econ.reconversion import count_active_producers, step_reconversion

        cfg = build_ejor_scenario("decentralized_adaptive", seed=106, num_agents=10, num_days=3, production_qty=6.5)
        eng = SimulationEngine(cfg)
        before_counts = count_active_producers(eng.states, eng.num_items)

        # Disable all producers of item 0 via NodeOutage
        item0_agents = [st for st in eng.states if st.current_produced_item == 0]
        self.assertGreater(len(item0_agents), 0)
        for st in item0_agents:
            st.current_production_qty = 0.0

        after_counts = count_active_producers(eng.states, eng.num_items)
        self.assertEqual(int(after_counts[0]), 0)
        self.assertEqual(int(np.sum(after_counts)), int(np.sum(before_counts)) - len(item0_agents))

        # Disabled agents must not start a new reconversion at day boundary (step=24)
        for st in item0_agents:
            st.deprivation_hours[2] = 50.0
        step_reconversion(24, eng.states, eng.items, eng.network, cfg)
        for st in item0_agents:
            self.assertIsNone(st.reconversion_target)
            self.assertEqual(st.current_production_qty, 0.0)

    def test_wilcoxon_asymptotic_reference_consistency(self) -> None:
        import math
        import recompute_paper1_stats as rps

        a = np.array([80.0, 75.0, 90.0, 70.0, 85.0, 60.0, 90.0, 75.0, 80.0, 65.0])
        b = np.array([80.0, 65.0, 80.0, 70.0, 75.0, 50.0, 80.0, 70.0, 70.0, 60.0])
        p_impl = rps.paired_wilcoxon_pvalue(a, b)

        # Independent rank-sum asymptotic reference (zero_method="wilcox", tie correction, 0.5 continuity)
        d = a - b
        nz = d[np.abs(d) > 1e-12]
        n = len(nz)
        abs_d = np.abs(nz)
        ranks = np.array([np.mean([j + 1 for j, v in enumerate(sorted(abs_d)) if v == val]) for val in abs_d])
        w_plus = float(np.sum(ranks[nz > 0]))
        _, counts = np.unique(abs_d, return_counts=True)
        tie_corr = float(np.sum(counts**3 - counts))
        mu = n * (n + 1) / 4.0
        var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
        z = max(0.0, (abs(w_plus - mu) - 0.5) / math.sqrt(var_w))
        p_ref = math.erfc(z / math.sqrt(2.0))
        self.assertAlmostEqual(p_impl, p_ref, places=12)

        # If SciPy is installed (e.g. reviewer environment), verify exact match with
        # scipy.stats.wilcoxon(..., zero_method="wilcox", correction=True, method="approx")
        try:
            from scipy.stats import wilcoxon as sp_wilcoxon  # type: ignore

            sp_p = float(sp_wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", correction=True, method="approx").pvalue)
            self.assertAlmostEqual(p_impl, sp_p, places=10)
        except ImportError:
            pass

        # Rounding sensitivity check on a realistic 30-seed Famine contrast
        import csv
        from pathlib import Path

        m_csv = Path("outputs/ejor_study/ejor_main_raw.csv")
        if m_csv.exists():
            with open(m_csv, encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            fb = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in rows if x["scenario"] == "Famine_Pulse_4d" and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
            rc = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in rows if x["scenario"] == "Famine_Pulse_4d" and x["architecture"] == "decentralized_reactive"], key=lambda z: int(z["seed"]))])
            p_raw = rps.paired_wilcoxon_pvalue(fb, rc)
            p_rnd = rps.paired_wilcoxon_pvalue(np.round(fb, 2), np.round(rc, 2))
            self.assertLess(abs(p_raw - p_rnd), 5e-4)

    def test_assemble_merge_corrected_partial_override_contract(self) -> None:
        import csv
        import tempfile
        from pathlib import Path
        import scripts.assemble_ejor_dataset as aed

        base = [{"id": str(i), "val": "old"} for i in range(5)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corr.csv"
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["id", "val"])
                w.writeheader()
                w.writerows([{"id": "1", "val": "new"}, {"id": "3", "val": "new"}])
            merged, rep = aed._merge_corrected(base, p, lambda r: r["id"], expected_count=2)
            self.assertEqual(rep, 2)
            self.assertEqual([r["val"] for r in merged], ["old", "new", "old", "new", "old"])
            with self.assertRaises(AssertionError):
                aed._merge_corrected(base, p, lambda r: r["id"], expected_count=3)

    def test_anti_herding_ignores_zero_capacity_outage_producer(self) -> None:
        from sim_control.feedback_controller import DistributedFeedbackController
        from sim_econ.engine import SimulationEngine

        cfg = build_ejor_scenario("decentralized_feedback", seed=100, num_agents=3, num_days=5, network_param_k=2, production_qty=6.0)
        # Agent 0 produces item 0, Agent 1 produces item 1, Agent 2 produces item 1 (critical item 0 has only Agent 0)
        cfg.agents[0].produced_item = 0
        cfg.agents[1].produced_item = 1
        cfg.agents[2].produced_item = 1
        eng = SimulationEngine(cfg)
        net = eng.network
        # Ensure Agent 1 is connected to Agent 0 and Agent 2
        for a, b in ((0, 1), (1, 2)):
            net.adjacency[a, b] = True
            net.adjacency[b, a] = True
            if b not in net._adj_lists[a]:
                net._adj_lists[a].append(b)
            if a not in net._adj_lists[b]:
                net._adj_lists[b].append(a)
        # Apply NodeOutage-style zero capacity to Agent 0 (the sole producer of item 0)
        eng.states[0].current_production_qty = 0.0
        eng.states[0].deprivation_hours[0] = 60.0  # high urgency u = 60/72 > 0.40
        eng.states[1].inventory[1] = 10.0  # surplus >= min_local_surplus (6.0)
        eng.states[1].inventory[0] = 0.0
        eng.states[0].inventory[0] = 0.0
        eng.states[2].inventory[0] = 0.0
        ctrl = DistributedFeedbackController(target_degree=2, switch_prob=1.0, cooldown_hours=0, anti_herding=True, enable_healing=False)
        ctrl(step=30, engine=eng)
        self.assertIn(0, (eng.states[1].current_produced_item, eng.states[2].current_produced_item))

    def test_assemble_imports_order_sensitivity_from_clean_assembled_dir(self) -> None:
        import hashlib
        import json
        import shutil
        import tempfile
        from pathlib import Path
        import scripts.assemble_ejor_dataset as aed

        src_dir = Path("outputs/ejor_study")
        if not (src_dir / "ejor_order_sensitivity.csv").exists():
            self.skipTest("ejor_order_sensitivity.csv not present in outputs/ejor_study")

        with tempfile.TemporaryDirectory() as td:
            tmp_out = Path(td)
            for fname in (
                "ejor_main_raw.csv",
                "ejor_scalability_raw.csv",
                "ejor_revision_raw.csv",
                "ejor_controller_sensitivity.csv",
                "ejor_famine_trajectories.csv",
                "ejor_order_sensitivity.csv",
            ):
                shutil.copy2(src_dir / fname, tmp_out / fname)

            orig_out = aed.OUT_DIR
            try:
                aed.OUT_DIR = tmp_out
                aed.main(require_corrected=False)
            finally:
                aed.OUT_DIR = orig_out

            assembled = tmp_out / "assembled"
            self.assertTrue((tmp_out / "ejor_order_sensitivity.csv").exists())
            self.assertTrue((assembled / "ejor_order_sensitivity.csv").exists())
            manifest = json.loads((assembled / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"].get("order_sensitivity"), 30)
            expected_sha = hashlib.sha256((assembled / "ejor_order_sensitivity.csv").read_bytes()).hexdigest()
            self.assertEqual(manifest["files"]["ejor_order_sensitivity.csv"]["sha256"], expected_sha)


if __name__ == "__main__":
    unittest.main()
