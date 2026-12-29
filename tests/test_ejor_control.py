"""Unit tests for the EJOR sim_control layer (disturbances, controllers, metrics)."""

import unittest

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
            if st.current_produced_item == 0:
                self.assertAlmostEqual(st.current_production_qty, 10.0)
            if st.current_produced_item == 1:
                self.assertAlmostEqual(st.current_production_qty, 20.0)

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


if __name__ == "__main__":
    unittest.main()
