"""Unified paired Wilcoxon statistical pipeline for all EJOR tables (Main, Scalability, Ablation, Sparse Centralized, ER).
Uses a single statistical procedure (recompute_paper1_stats.paired_wilcoxon_pvalue, matched_rank_biserial, holm_bonferroni).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recompute_paper1_stats import holm_bonferroni, matched_rank_biserial, paired_wilcoxon_pvalue

OUT_DIR = ROOT / "outputs" / "ejor_study"


def main(data_dir: Path | str = OUT_DIR) -> None:
    d_dir = Path(data_dir)
    m_rows = list(csv.DictReader(open(d_dir / "ejor_main_raw.csv", encoding="utf-8")))
    sc_rows = list(csv.DictReader(open(d_dir / "ejor_scalability_raw.csv", encoding="utf-8")))
    rv_rows = list(csv.DictReader(open(d_dir / "ejor_revision_raw.csv", encoding="utf-8")))

    scens = ["Baseline_Tight", "Famine_Pulse_4d", "Tech_Disruption", "Link_Failure_75", "Node_Outage_40"]
    lines: List[str] = ["=== UNIFIED EJOR STATISTICS (recompute_paper1_stats.paired_wilcoxon_pvalue) ==="]

    for sc in scens:
        fb_s = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        fb_c = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        ps_s, ps_c, st_s, st_c = [], [], [], []
        for ar in ("decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "centralized_benchmark"):
            os_ = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
            oc_ = np.array([float(r["mean_consensus_cv"]) for r in sorted([x for x in m_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
            ps_s.append(paired_wilcoxon_pvalue(fb_s, os_))
            ps_c.append(paired_wilcoxon_pvalue(fb_c, oc_))
            d_s = fb_s - os_
            st_s.append((ar, float(np.mean(d_s)), float(1.96 * np.std(d_s, ddof=1) / np.sqrt(len(d_s))), matched_rank_biserial(fb_s, os_)))
            st_c.append((float(np.mean(fb_c - oc_)),))
        lines.append(f"[{sc}]")
        for (ar, ms, cis, rbs), phs, (mc,), phc in zip(st_s, holm_bonferroni(ps_s), st_c, holm_bonferroni(ps_c)):
            lines.append(f"  FB vs {ar:22s} | dSurv={ms:+6.2f} +- {cis:5.2f} (r={rbs:+.2f}, pH={phs:.3e}) | dCV={mc:+.4f} (pH={phc:.3e})")

    lines.append("\n=== ABLATION (Holm m=5) & INTERACTION S ===")
    get_a = lambda arm: sorted([x for x in rv_rows if x["campaign"] == "ablation" and x["arm"] == arm], key=lambda z: int(z["seed"]))
    fs = np.array([float(r["survival_final_pct"]) for r in get_a("6_Full_Damped_FB")])
    fc = np.array([float(r["mean_consensus_cv"]) for r in get_a("6_Full_Damped_FB")])
    ps_s, ps_c, lbls, ss = [], [], [], []
    for arm in ("1_Reactive", "2_Healing_Only", "3_Reconfig_Raw", "4_Reconfig_AntiHerd", "5_Reconfig_Damped"):
        rs = get_a(arm)
        sa = np.array([float(r["survival_final_pct"]) for r in rs])
        ca = np.array([float(r["mean_consensus_cv"]) for r in rs])
        ps_s.append(paired_wilcoxon_pvalue(fs, sa))
        ps_c.append(paired_wilcoxon_pvalue(fc, ca))
        lbls.append(arm)
        ss.append((float(np.mean(fs - sa)), float(1.96 * np.std(fs - sa, ddof=1) / np.sqrt(30)), matched_rank_biserial(fs, sa), float(np.mean(fc - ca))))
    for l, (ms, ci, rrb, mc), phs, phc in zip(lbls, ss, holm_bonferroni(ps_s), holm_bonferroni(ps_c)):
        lines.append(f"  Full vs {l:20s}: dSurv={ms:+.2f}+-{ci:.2f} (r={rrb:+.2f}, pH={phs:.3e}) | dCV={mc:+.4f} (pH={phc:.3e})")
    y00 = np.array([float(r["survival_final_pct"]) for r in get_a("1_Reactive")])
    y10 = np.array([float(r["survival_final_pct"]) for r in get_a("2_Healing_Only")])
    y01 = np.array([float(r["survival_final_pct"]) for r in get_a("5_Reconfig_Damped")])
    s_int = fs - y10 - y01 + y00
    lines.append(f"  Interaction S = {np.mean(s_int):+.2f} +- {1.96*np.std(s_int, ddof=1)/np.sqrt(30):.2f} (r={matched_rank_biserial(s_int, np.zeros_like(s_int)):+.2f}, p={paired_wilcoxon_pvalue(s_int, np.zeros_like(s_int)):.3e})")

    lines.append("\n=== SPARSE CENTRALIZED (Holm m=3) ===")
    smap = {"baseline": "Baseline_Tight", "famine": "Famine_Pulse_4d", "link_failure": "Link_Failure_75"}
    ps, res = [], []
    for sr, sm in smap.items():
        fb = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in m_rows if x["scenario"] == sm and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
        cs = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in rv_rows if x["campaign"] == "sparse_central" and x["scenario"] == sr], key=lambda z: int(z["seed"]))])
        ps.append(paired_wilcoxon_pvalue(fb, cs))
        res.append((sr, float(np.mean(fb - cs)), float(1.96 * np.std(fb - cs, ddof=1) / np.sqrt(30)), matched_rank_biserial(fb, cs)))
    for (sr, m, ci, rrb), ph in zip(res, holm_bonferroni(ps)):
        lines.append(f"  FB vs SparseCentral ({sr:12s}): dSurv={m:+.2f}+-{ci:.2f} (r={rrb:+.2f}, pH={ph:.3e})")

    lines.append("\n=== ER TOPOLOGY (Holm m=2) ===")
    eps, ers = [], []
    for sr in ("baseline", "famine"):
        rr = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in rv_rows if x["campaign"] == "er_topology" and x["scenario"] == sr and x["arm"] == "ER_Reactive"], key=lambda z: int(z["seed"]))])
        rf = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in rv_rows if x["campaign"] == "er_topology" and x["scenario"] == sr and x["arm"] == "ER_Damped_FB"], key=lambda z: int(z["seed"]))])
        eps.append(paired_wilcoxon_pvalue(rf, rr))
        ers.append((sr, float(np.mean(rf - rr)), float(1.96 * np.std(rf - rr, ddof=1) / np.sqrt(30)), matched_rank_biserial(rf, rr)))
    for (sr, m, ci, rrb), ph in zip(ers, holm_bonferroni(eps)):
        lines.append(f"  ER_FB vs ER_Reactive ({sr:10s}): dSurv={m:+.2f}+-{ci:.2f} (r={rrb:+.2f}, pH={ph:.3e})")

    out = "\n".join(lines)
    (d_dir / "ejor_harmonized_stats.txt").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
