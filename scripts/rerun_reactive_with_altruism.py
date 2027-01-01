"""Re-run the 260 new decentralized_reactive simulations (plus 30 reused Famine records = 290 updated)
with harmonized altruism=True, update all EJOR CSVs, and compute statistics.
"""

from __future__ import annotations

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_control.controllers import build_ejor_scenario, run_ejor_trial
from sim_control.disturbances import DisturbanceSchedule, LinkFailure, NodeOutage, SupplyShock
from sim_control.metrics import ControlStepTracker
from sim_econ.engine import SimulationEngine

OUT_DIR = ROOT / "outputs" / "ejor_study"


def _dist(scen: str) -> Tuple[List[Any], int | None]:
    if scen in ("Baseline_Tight", "baseline"):
        return [], None
    if scen in ("Famine_Pulse_4d", "famine"):
        return [SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)], 240
    if scen == "Tech_Disruption":
        return [SupplyShock(start_step=240, end_step=960, item_ids=[2], factor=3.0)], 240
    if scen == "Link_Failure_75":
        return [LinkFailure(trigger_step=240, drop_fraction=0.75, rng_seed=999)], 240
    if scen == "Node_Outage_40":
        return [NodeOutage(trigger_step=240, fraction=0.40, rng_seed=999)], 240
    raise ValueError(scen)


def _run_main_job(t: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    scen, seed = t
    d, ss = _dist(scen)
    return scen, seed, run_ejor_trial("decentralized_reactive", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5, disturbances=d, shock_step=ss)


def _run_scale_job(t: Tuple[int, int]) -> Tuple[int, int, Dict[str, Any]]:
    n, seed = t
    return n, seed, run_ejor_trial("decentralized_reactive", seed=seed, num_agents=n, num_days=40, network_param_k=4, production_qty=6.5)


def _run_traj_job(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    cfg = build_ejor_scenario("decentralized_reactive", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5)
    eng = SimulationEngine(cfg)
    tr = ControlStepTracker(cfg.total_steps)
    sched = DisturbanceSchedule([SupplyShock(start_step=240, end_step=336, item_ids=[0, 1], factor=0.25)])
    hist = eng.run(step_hook=sched, post_step_hook=tr)
    return 100.0 * hist.alive_count / 30.0, tr.price_consensus_cv


def _run_er_job(t: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    scen, seed = t
    d, ss = _dist(scen)
    return scen, seed, run_ejor_trial("decentralized_reactive", seed=seed, num_agents=30, num_days=40, network_param_k=4, production_qty=6.5, disturbances=d, shock_step=ss, network_topology="erdos_renyi")


def _w_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    d = x - y
    valid = ~np.isnan(d)
    d = d[valid]
    if len(d) == 0:
        return float("nan"), float("nan"), 1.0, 0.0
    m = float(np.mean(d))
    ci = float(1.96 * np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    nz = d[np.abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return m, ci, 1.0, 0.0
    ab = np.abs(nz)
    ord_ = np.argsort(ab)
    sa = ab[ord_]
    rk = np.empty(n)
    ta = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sa[j] - sa[i]) <= 1e-12:
            j += 1
        rk[ord_[i:j]] = 0.5 * (i + 1 + j)
        t = j - i
        if t > 1:
            ta += t * (t * t - 1)
        i = j
    wp = float(np.sum(rk[nz > 0]))
    wn = float(np.sum(rk[nz < 0]))
    rrb = (wp - wn) / (n * (n + 1) / 2.0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - ta / 2.0) / 24.0
    if var <= 0.0:
        return m, ci, 1.0, rrb
    z = (min(wp, wn) - mu) / math.sqrt(var)
    return m, ci, float(math.erfc(abs(z) / math.sqrt(2.0))), rrb


def _holm(ps: List[float]) -> List[float]:
    idx = sorted(enumerate(ps), key=lambda x: x[1])
    adj = [0.0] * len(ps)
    prev = 0.0
    for r, (i, p) in enumerate(idx):
        adj[i] = min(1.0, max(prev, p * (len(ps) - r)))
        prev = adj[i]
    return adj


def main() -> None:
    scens = ["Baseline_Tight", "Famine_Pulse_4d", "Tech_Disruption", "Link_Failure_75", "Node_Outage_40"]

    # 1. Main 150 Reactive runs
    print("1/4 Running 150 main Reactive runs...", flush=True)
    main_res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for sc, sd, res in ex.map(_run_main_job, [(sc, s) for sc in scens for s in range(100, 130)]):
            main_res[(sc, sd)] = res

    main_csv = OUT_DIR / "ejor_main_raw.csv"
    m_rows = list(csv.DictReader(open(main_csv, encoding="utf-8")))
    m_fields = list(m_rows[0].keys())
    for r in m_rows:
        if r["architecture"] == "decentralized_reactive":
            res = main_res[(r["scenario"], int(r["seed"]))]
            for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "final_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                if k in r:
                    v = res[k]
                    r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
    with open(main_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m_fields); w.writeheader(); w.writerows(m_rows)

    # Update ejor_main_summary.csv
    sum_csv = OUT_DIR / "ejor_main_summary.csv"
    s_rows = list(csv.DictReader(open(sum_csv, encoding="utf-8")))
    s_fields = list(s_rows[0].keys())
    for sr in s_rows:
        if sr["architecture"] == "decentralized_reactive":
            sub = [r for r in m_rows if r["scenario"] == sr["scenario"] and r["architecture"] == "decentralized_reactive"]
            for col in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                vals = [float(r[col]) for r in sub if r[col].lower() != "nan"]
                if f"{col}_mean" in sr:
                    sr[f"{col}_mean"] = f"{np.mean(vals):.6f}"
                    sr[f"{col}_sd"] = f"{np.std(vals, ddof=1):.6f}" if len(vals) > 1 else "0.0"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=s_fields); w.writeheader(); w.writerows(s_rows)

    # 2. Scalability 40 Reactive runs
    print("2/4 Running 40 scalability Reactive runs...", flush=True)
    sc_res: Dict[Tuple[int, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for n, sd, res in ex.map(_run_scale_job, [(n, s) for n in (30, 60, 120, 200) for s in range(200, 210)]):
            sc_res[(n, sd)] = res
    sc_csv = OUT_DIR / "ejor_scalability_raw.csv"
    sc_rows = list(csv.DictReader(open(sc_csv, encoding="utf-8")))
    sc_fields = list(sc_rows[0].keys())
    for r in sc_rows:
        if r["architecture"] == "decentralized_reactive":
            res = sc_res[(int(r["num_agents"]), int(r["seed"]))]
            for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                if k in r:
                    v = res[k]
                    r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
    with open(sc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sc_fields); w.writeheader(); w.writerows(sc_rows)

    # 3. Trajectory 10 Reactive runs
    print("3/4 Running 10 trajectory Reactive runs...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        t_out = list(ex.map(_run_traj_job, range(100, 110)))
    sm = np.mean(np.vstack([x[0] for x in t_out]), axis=0)
    cm = np.nanmean(np.vstack([x[1] for x in t_out]), axis=0)
    tr_csv = OUT_DIR / "ejor_famine_trajectories.csv"
    tr_rows = list(csv.DictReader(open(tr_csv, encoding="utf-8")))
    for r in tr_rows:
        if r["architecture"] == "decentralized_reactive":
            t = int(r["step"])
            r["surv_mean"] = str(round(float(sm[t]), 3))
            r["cv_mean"] = str(round(float(cm[t]), 5)) if np.isfinite(cm[t]) else ""
    with open(tr_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "architecture", "surv_mean", "cv_mean"]); w.writeheader(); w.writerows(tr_rows)

    # 4. Revision ER 60 Reactive runs + Ablation 1_Reactive (copy from main Famine Reactive)
    print("4/4 Running 60 ER Reactive runs...", flush=True)
    er_res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for sc, sd, res in ex.map(_run_er_job, [(sc, s) for sc in ("baseline", "famine") for s in range(100, 130)]):
            er_res[(sc, sd)] = res
    rev_csv = OUT_DIR / "ejor_revision_raw.csv"
    rv_rows = list(csv.DictReader(open(rev_csv, encoding="utf-8")))
    rv_fields = list(rv_rows[0].keys())
    for r in rv_rows:
        if r["campaign"] == "ablation" and r["arm"] == "1_Reactive":
            res = main_res[("Famine_Pulse_4d", int(r["seed"]))]
            for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                v = res[k]
                r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
        elif r["campaign"] == "er_topology" and r["arm"] == "ER_Reactive":
            res = er_res[(r["scenario"], int(r["seed"]))]
            for k in ("survival_final_pct", "mean_trades_per_hour", "mean_consensus_cv", "mean_viability_margin", "total_comm_messages"):
                v = res[k]
                r[k] = f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else ("nan" if isinstance(v, float) else str(v))
    with open(rev_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rv_fields); w.writeheader(); w.writerows(rv_rows)

    # Compute uniform stats
    lines: List[str] = ["=== REACTIVE HARMONIZED (altruism=True) SUMMARY ==="]
    for sc in scens:
        sub = [r for r in m_rows if r["scenario"] == sc and r["architecture"] == "decentralized_reactive"]
        surv = np.array([float(r["survival_final_pct"]) for r in sub])
        trd = np.array([float(r["mean_trades_per_hour"]) for r in sub])
        cvs = np.array([float(r["mean_consensus_cv"]) for r in sub if r["mean_consensus_cv"].lower() != "nan"])
        vm = np.array([float(r["mean_viability_margin"]) for r in sub])
        ql = np.array([float(r["total_comm_messages"]) for r in sub])
        lines.append(f"{sc:18s} | Surv={surv.mean():5.1f} +- {surv.std(ddof=1):4.1f}% | Trades={trd.mean():.2f} | CV={cvs.mean():.3f} | VM={vm.mean():.3f} | QL={ql.mean():,.0f}")

        fb_s = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        fb_c = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        ps_s, ps_c, st_s, st_c = [], [], [], []
        for ar in ("decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "centralized_benchmark"):
            os_ = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
            oc_ = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
            ms, cis, ps, rbs = _w_test(fb_s, os_)
            mc, cic, pc, rbc = _w_test(fb_c, oc_)
            ps_s.append(ps); ps_c.append(pc)
            st_s.append((ar, ms, cis, rbs)); st_c.append((mc,))
        for (ar, ms, cis, rbs), phs, (mc,), phc in zip(st_s, _holm(ps_s), st_c, _holm(ps_c)):
            lines.append(f"  FB vs {ar:22s} | dSurv={ms:+6.2f} +- {cis:5.2f} (r_rb={rbs:+.2f}, pH={phs:.2e}) | dCV={mc:+.4f} (pH={phc:.2e})")

    lines.append("\n=== SCALABILITY REACTIVE ===")
    for n in (30, 60, 120, 200):
        sub = [r for r in sc_rows if int(r["num_agents"]) == n and r["architecture"] == "decentralized_reactive"]
        surv = np.array([float(r["survival_final_pct"]) for r in sub])
        cvs = np.array([float(r["mean_consensus_cv"]) for r in sub if r["mean_consensus_cv"].lower() != "nan"])
        ql = np.array([float(r["total_comm_messages"]) for r in sub])
        lines.append(f"N={n:3d} | Surv={surv.mean():5.1f} +- {surv.std(ddof=1):4.1f}% | CV={cvs.mean():.3f} | QL={ql.mean():,.0f}")

    lines.append("\n=== ABLATION UNIFORM STATS & INTERACTION S ===")
    get_a = lambda arm: sorted([x for x in rv_rows if x["campaign"] == "ablation" and x["arm"] == arm], key=lambda z: int(z["seed"]))
    full_s = np.array([float(r["survival_final_pct"]) for r in get_a("6_Full_Damped_FB")])
    full_c = np.array([float(r["mean_consensus_cv"]) for r in get_a("6_Full_Damped_FB")])
    ps_s, ps_c, lbls, st_s, st_c = [], [], [], [], []
    for arm in ("1_Reactive", "2_Healing_Only", "3_Reconfig_Raw", "4_Reconfig_AntiHerd", "5_Reconfig_Damped"):
        rs = get_a(arm)
        s_a = np.array([float(r["survival_final_pct"]) for r in rs])
        c_a = np.array([float(r["mean_consensus_cv"]) for r in rs])
        ms, cis, ps, rbs = _w_test(full_s, s_a)
        mc, cic, pc, rbc = _w_test(full_c, c_a)
        lbls.append(arm); ps_s.append(ps); ps_c.append(pc); st_s.append((ms, cis, rbs)); st_c.append((mc,))
    for lbl, (ms, cis, rbs), phs, (mc,), phc in zip(lbls, st_s, _holm(ps_s), st_c, _holm(ps_c)):
        lines.append(f"  Full vs {lbl:20s} | dSurv={ms:+6.2f} +- {cis:5.2f} (r_rb={rbs:+.2f}, pH={phs:.2e}) | dCV={mc:+.4f} (pH={phc:.2e})")
    y00 = np.array([float(r["survival_final_pct"]) for r in get_a("1_Reactive")])
    y10 = np.array([float(r["survival_final_pct"]) for r in get_a("2_Healing_Only")])
    y01 = np.array([float(r["survival_final_pct"]) for r in get_a("5_Reconfig_Damped")])
    s_int = full_s - y10 - y01 + y00
    ms, cis, p_int, rbs_int = _w_test(s_int, np.zeros_like(s_int))
    lines.append(f"  Interaction S = {ms:+.2f} +- {cis:.2f} pp (r_rb={rbs_int:+.2f}, p_raw={p_int:.2e})")

    lines.append("\n=== ER REACTIVE HARMONIZED ===")
    er_ps, er_st = [], []
    for sc in ("baseline", "famine"):
        rr = sorted([x for x in rv_rows if x["campaign"] == "er_topology" and x["scenario"] == sc and x["arm"] == "ER_Reactive"], key=lambda z: int(z["seed"]))
        rf = sorted([x for x in rv_rows if x["campaign"] == "er_topology" and x["scenario"] == sc and x["arm"] == "ER_Damped_FB"], key=lambda z: int(z["seed"]))
        sr = np.array([float(r["survival_final_pct"]) for r in rr])
        sf = np.array([float(r["survival_final_pct"]) for r in rf])
        cr = np.array([float(r["mean_consensus_cv"]) for r in rr if r["mean_consensus_cv"].lower() != "nan"])
        tr = np.array([float(r["mean_trades_per_hour"]) for r in rr])
        ql = np.array([float(r["total_comm_messages"]) for r in rr])
        ms, cis, ps, rbs = _w_test(sf, sr)
        er_ps.append(ps)
        er_st.append((sc, sr.mean(), sr.std(ddof=1), cr.mean(), tr.mean(), ql.mean(), ms, cis, rbs))
    for (sc, sm_, ssd, cm_, tm_, qm_, ms, cis, rbs), ph in zip(er_st, _holm(er_ps)):
        lines.append(f"  {sc:10s} ER_Reactive: Surv={sm_:5.1f} +- {ssd:4.1f}%, CV={cm_:.3f}, Trades={tm_:.2f}, QL={qm_:,.0f} | FB vs ER_Reac: dSurv={ms:+.2f} +- {cis:.2f} (r_rb={rbs:+.2f}, pH={ph:.2e})")

    out = "\n".join(lines)
    (OUT_DIR / "ejor_harmonized_stats.txt").write_text(out, encoding="utf-8")
    print("\n" + out, flush=True)


if __name__ == "__main__":
    main()
