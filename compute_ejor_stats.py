"""Compute formal EJOR statistical summaries, paired Wilcoxon contrasts, and Holm-Bonferroni adjustments."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from recompute_paper1_stats import holm_bonferroni, matched_rank_biserial, paired_wilcoxon_pvalue


SCENARIOS = (
    "Baseline_Tight",
    "Famine_Pulse_4d",
    "Tech_Disruption",
    "Link_Failure_75",
    "Node_Outage_40",
)

ARCHITECTURES = (
    "decentralized_reactive",
    "decentralized_adaptive",
    "undamped_feedback",
    "decentralized_feedback",
    "centralized_benchmark",
)

CONTRASTS: List[Tuple[str, str, str]] = [
    ("Feedback vs Reactive", "decentralized_feedback", "decentralized_reactive"),
    ("Feedback vs Adaptive", "decentralized_feedback", "decentralized_adaptive"),
    ("Feedback vs Undamped", "decentralized_feedback", "undamped_feedback"),
    ("Feedback vs Centralized", "decentralized_feedback", "centralized_benchmark"),
]


def _f(val: str) -> float:
    return float(val) if val not in ("", "nan", "NaN", "None") else float("nan")


def main(data_dir: Path | str = Path("outputs/ejor_study")) -> None:
    out_dir = Path(data_dir)
    main_rows = list(csv.DictReader(open(out_dir / "ejor_main_raw.csv", encoding="utf-8")))
    scale_rows = list(csv.DictReader(open(out_dir / "ejor_scalability_raw.csv", encoding="utf-8")))

    # 1. Main summary
    sum_rows: List[Dict[str, Any]] = []
    for sc in SCENARIOS:
        for arch in ARCHITECTURES:
            sub = [r for r in main_rows if r["scenario"] == sc and r["architecture"] == arch]
            surv = np.array([_f(r["survival_final_pct"]) for r in sub])
            tr = np.array([_f(r["mean_trades_per_hour"]) for r in sub])
            cv = np.array([_f(r["mean_consensus_cv"]) for r in sub])
            vm = np.array([_f(r["mean_viability_margin"]) for r in sub])
            msgs = np.array([_f(r["total_comm_messages"]) for r in sub])
            if sub and "recovery_status" in sub[0]:
                rec_obs = np.array([_f(r["recovery_time_hours"]) for r in sub if r.get("recovery_status") == "observed"])
                rec_v = rec_obs[np.isfinite(rec_obs)]
                rec_legacy_n = sum(1 for r in sub if r.get("recovery_status") == "immediate_threshold_met_legacy")
                rec_censored_n = sum(1 for r in sub if r.get("recovery_status") == "censored")
            else:
                rec = np.array([_f(r["recovery_time_hours"]) for r in sub])
                rec_v = rec[np.isfinite(rec) & (rec > 0.0)]
                rec_legacy_n = int(np.sum(np.isfinite(rec) & (rec == 0.0)))
                rec_censored_n = int(np.sum(~np.isfinite(rec))) if sc != "Baseline_Tight" else 0
            sum_rows.append({
                "scenario": sc,
                "architecture": arch,
                "n": len(sub),
                "surv_mean": round(float(np.mean(surv)), 2),
                "surv_sd": round(float(np.std(surv, ddof=1)), 2),
                "trades_mean": round(float(np.mean(tr)), 2),
                "cv_mean": round(float(np.nanmean(cv)), 4),
                "cv_sd": round(float(np.nanstd(cv, ddof=1)), 4),
                "viability_mean": round(float(np.mean(vm)), 4),
                "msgs_mean": round(float(np.mean(msgs)), 0),
                "rec_n": int(len(rec_v)),
                "rec_mean_h": round(float(np.mean(rec_v)), 2) if len(rec_v) > 0 else "",
                "rec_legacy_n": int(rec_legacy_n),
                "rec_censored_n": int(rec_censored_n),
            })

    with open(out_dir / "ejor_main_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 2. Paired Wilcoxon contrasts across 30 matched seeds
    c_rows: List[Dict[str, Any]] = []
    for sc in SCENARIOS:
        by_arch = {
            arch: {int(r["seed"]): r for r in main_rows if r["scenario"] == sc and r["architecture"] == arch}
            for arch in ARCHITECTURES
        }
        raw_p_surv: List[float] = []
        raw_p_cv: List[float] = []
        tmp_list: List[Dict[str, Any]] = []
        for cname, a1, a2 in CONTRASTS:
            seeds = sorted(set(by_arch[a1]) & set(by_arch[a2]))
            s1 = np.array([_f(by_arch[a1][s]["survival_final_pct"]) for s in seeds])
            s2 = np.array([_f(by_arch[a2][s]["survival_final_pct"]) for s in seeds])
            ds = s1 - s2
            ds_m = float(np.mean(ds))
            ds_ci = 1.96 * float(np.std(ds, ddof=1)) / math.sqrt(len(ds))
            ps = paired_wilcoxon_pvalue(s1, s2)
            rrbs = matched_rank_biserial(s1, s2)

            c1 = np.array([_f(by_arch[a1][s]["mean_consensus_cv"]) for s in seeds])
            c2 = np.array([_f(by_arch[a2][s]["mean_consensus_cv"]) for s in seeds])
            mask_c = np.isfinite(c1) & np.isfinite(c2)
            dc = c1[mask_c] - c2[mask_c]
            dc_m = float(np.mean(dc))
            dc_ci = 1.96 * float(np.std(dc, ddof=1)) / math.sqrt(len(dc))
            pc = paired_wilcoxon_pvalue(c1[mask_c], c2[mask_c])

            raw_p_surv.append(ps)
            raw_p_cv.append(pc)
            tmp_list.append({
                "scenario": sc,
                "contrast": cname,
                "n": len(seeds),
                "surv_diff": round(ds_m, 2),
                "surv_ci95": round(ds_ci, 2),
                "surv_rrb": round(rrbs, 3),
                "surv_p_raw": f"{ps:.3e}",
                "cv_diff": round(dc_m, 4),
                "cv_ci95": round(dc_ci, 4),
                "cv_p_raw": f"{pc:.3e}",
            })
        holm_s = holm_bonferroni(raw_p_surv)
        holm_c = holm_bonferroni(raw_p_cv)
        for row, hs, hc in zip(tmp_list, holm_s, holm_c):
            row["surv_p_holm"] = f"{hs:.3e}"
            row["cv_p_holm"] = f"{hc:.3e}"
            c_rows.append(row)

    with open(out_dir / "ejor_contrasts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(c_rows[0].keys()))
        w.writeheader()
        w.writerows(c_rows)

    # 3. Scalability summary
    sc_rows: List[Dict[str, Any]] = []
    ns = sorted({int(r["num_agents"]) for r in scale_rows})
    for n_ag in ns:
        msgs_by_arch: Dict[str, float] = {}
        for arch in ("decentralized_reactive", "decentralized_feedback", "centralized_benchmark"):
            sub = [r for r in scale_rows if int(r["num_agents"]) == n_ag and r["architecture"] == arch]
            surv = np.array([_f(r["survival_final_pct"]) for r in sub])
            cv = np.array([_f(r["mean_consensus_cv"]) for r in sub])
            msgs = np.array([_f(r["total_comm_messages"]) for r in sub])
            elap = np.array([_f(r["elapsed_s"]) for r in sub])
            msgs_by_arch[arch] = float(np.mean(msgs))
            sc_rows.append({
                "num_agents": n_ag,
                "architecture": arch,
                "n": len(sub),
                "surv_mean": round(float(np.mean(surv)), 2),
                "surv_sd": round(float(np.std(surv, ddof=1)), 2),
                "cv_mean": round(float(np.nanmean(cv)), 4),
                "msgs_mean": round(float(np.mean(msgs)), 0),
                "elapsed_mean_s": round(float(np.mean(elap)), 2),
                "msg_reduction_vs_central": "",
            })
        red = msgs_by_arch["centralized_benchmark"] / max(1.0, msgs_by_arch["decentralized_feedback"])
        for r in sc_rows:
            if r["num_agents"] == n_ag and r["architecture"] == "decentralized_feedback":
                r["msg_reduction_vs_central"] = f"{red:.1f}x"

    with open(out_dir / "ejor_scalability_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sc_rows[0].keys()))
        w.writeheader()
        w.writerows(sc_rows)

    print("Saved ejor_main_summary.csv, ejor_contrasts.csv, ejor_scalability_summary.csv")
    print("\n=== PAIRED CONTRASTS (Holm-Bonferroni) ===")
    for r in c_rows:
        print(
            f"{r['scenario']:16s} | {r['contrast']:24s} | dSurv={r['surv_diff']:+6.2f}+-{r['surv_ci95']:4.2f} "
            f"(r={r['surv_rrb']:+.2f}, pH={r['surv_p_holm']}) | dCV={r['cv_diff']:+.4f} (pH={r['cv_p_holm']})"
        )


if __name__ == "__main__":
    main()
