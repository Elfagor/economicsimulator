"""Recompute exact Paper 1 summary, planned paired contrasts, exploratory EOD x Money interaction, and Markdown tables.

Applies all final methodological corrections without needing to re-run the 300 simulations:
  1. Positive-wealth Gini (NaN when total wealth == 0, reporting valid n).
  2. Undefined HHI (NaN / N/A when zero non-consumption payments occur: F000, F010).
  3. True Aggregate Goods Wealth Share: S_G = (18 * gw_all) / (18 * gw_all + 12 * sw_all), parity = 0.60.
  4. Matched-pairs rank-biserial correlation (r_rb) for paired Wilcoxon tests.
  5. Marks distributional summary & inference as N/A (n=...) when n_pos < 5 (F000, F010).
  6. Adds the exploratory EOD x Local Money interaction test (diff-in-diff across matched seeds).
  7. Generates outputs/paper1_study/paper1_tables.md directly so the pipeline is unified.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

try:
    from scipy import stats as _sp_stats  # type: ignore
except ImportError:
    _sp_stats = None


FACTORIAL_CELLS: List[Tuple[str, bool, bool, bool]] = [
    ("F000_NoResell_NoDisc_NoMon", False, False, False),
    ("F010_NoResell_Disc_NoMon",   False, True,  False),
    ("F100_Resell_NoDisc_NoMon",   True,  False, False),
    ("F110_Resell_Disc_NoMon",     True,  True,  False),
    ("F101_Resell_NoDisc_Mon",     True,  False, True),
    ("F111_Resell_Disc_Mon",       True,  True,  True),
]

PLANNED_CONTRASTS: List[Tuple[str, str, str]] = [
    ("Resell (No EOD)",       "F100_Resell_NoDisc_NoMon", "F000_NoResell_NoDisc_NoMon"),
    ("Resell (With EOD)",     "F110_Resell_Disc_NoMon",   "F010_NoResell_Disc_NoMon"),
    ("Money (No EOD)",        "F101_Resell_NoDisc_Mon",   "F100_Resell_NoDisc_NoMon"),
    ("Money (With EOD)",      "F111_Resell_Disc_Mon",     "F110_Resell_Disc_NoMon"),
    ("EOD Package (Under Mon)", "F111_Resell_Disc_Mon",   "F101_Resell_NoDisc_Mon"),
]


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def paired_wilcoxon_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank test across matched seeds (NaN-safe)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    diff = diff[np.abs(diff) > 1e-12]
    n = diff.size
    if n == 0:
        return 1.0
    if _sp_stats is not None:
        try:
            res = _sp_stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox", correction=True, method="approx")
            return float(res.pvalue)
        except Exception:
            pass
    abs_d = np.abs(diff)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        t_cnt = j - i
        if t_cnt > 1:
            tie_corr += t_cnt ** 3 - t_cnt
        i = j
    w_plus = float(np.sum(ranks[diff > 0]))
    mu = n * (n + 1.0) / 4.0
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = max(0.0, (abs(w_plus - mu) - 0.5) / math.sqrt(var_w))
    return float(min(1.0, max(0.0, 2.0 * (1.0 - _norm_cdf(z)))))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _fmt_p(p: Any) -> str:
    pv = float(p)
    return "<0.001" if pv < 0.001 else f"{pv:.3f}"


def _ci95(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0.0
    return float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


def matched_rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation r_rb in [-1, 1] (Kerby 2014)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    diff = diff[np.abs(diff) > 1e-12]
    n = diff.size
    if n == 0:
        return 0.0
    abs_d = np.abs(diff)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    w_plus = float(np.sum(ranks[diff > 0]))
    w_minus = float(np.sum(ranks[diff < 0]))
    total_r = w_plus + w_minus
    return float((w_plus - w_minus) / total_r) if total_r > 0 else 0.0


def _parse_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    return float(val)


def _compute_sg(rows: List[Dict[str, Any]]) -> np.ndarray:
    gw = np.array([float(r["goods_w_all"]) for r in rows], dtype=float)
    sw = np.array([float(r["serv_w_all"]) for r in rows], dtype=float)
    n_goods_list: List[float] = []
    n_serv_list: List[float] = []
    for r in rows:
        if r.get("n_goods_agents") not in (None, "") and r.get("n_serv_agents") not in (None, ""):
            n_goods_list.append(float(r["n_goods_agents"]))
            n_serv_list.append(float(r["n_serv_agents"]))
        else:
            n_ag = int(r.get("n_agents", 30))
            ng = round(0.6 * n_ag)
            n_goods_list.append(float(ng))
            n_serv_list.append(float(n_ag - ng))
    n_goods = np.array(n_goods_list, dtype=float)
    n_serv = np.array(n_serv_list, dtype=float)
    agg_g = n_goods * gw
    agg_s = n_serv * sw
    agg_tot = agg_g + agg_s
    return np.where(agg_tot > 1e-9, agg_g / np.where(agg_tot > 1e-9, agg_tot, 1.0), np.nan)


def recompute_from_dir(out_dir: Path = Path("outputs/paper1_study")) -> None:
    with (out_dir / "factorial_raw.csv").open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    by_t: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw_rows:
        by_t.setdefault(r["treatment"], []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for label, resell, disc, mon in FACTORIAL_CELLS:
        tr = sorted(by_t[label], key=lambda x: int(x["seed"]))
        surv = np.array([float(r["survival_pct"]) for r in tr])
        gw = np.array([float(r["goods_w_all"]) for r in tr])
        sw = np.array([float(r["serv_w_all"]) for r in tr])
        pos_w = (gw + sw) > 1e-9

        g_al_all = np.array([_parse_float(r["gini_alive"]) for r in tr])
        g_all_raw = np.array([_parse_float(r["gini_all"]) for r in tr])
        g_al_pos = g_al_all[pos_w & np.isfinite(g_al_all)]
        g_all_pos = g_all_raw[pos_w & np.isfinite(g_all_raw)]

        s_g = _compute_sg(tr)
        valid_sg = s_g[np.isfinite(s_g)]

        gs_r = np.array([_parse_float(r["gs_ratio_all"]) for r in tr])
        valid_r = gs_r[np.isfinite(gs_r)]

        m_acc = np.array([float(r["mon_accept_pct"]) for r in tr])
        # HHI is undefined when zero non-consumption payments occurred
        m_hhi_raw = np.array([
            _parse_float(r["mon_hhi"]) if float(r["mon_accept_pct"]) > 0.0 else float("nan")
            for r in tr
        ])
        valid_hhi = m_hhi_raw[np.isfinite(m_hhi_raw)]
        m_ag = np.array([float(r["mon_agents_pct"]) for r in tr])
        m_per = np.array([_parse_float(r["mon_persist_pct"]) for r in tr])
        valid_per = m_per[np.isfinite(m_per)]

        npos = int(np.sum(pos_w))
        summary_rows.append({
            "treatment": label,
            "resell": int(resell),
            "eod_disc": int(disc),
            "money": int(mon),
            "seeds": len(tr),
            "surv_mean": round(float(np.mean(surv)), 2),
            "surv_sd": round(float(np.std(surv, ddof=1)), 2),
            "surv_ci95": round(_ci95(surv), 2),
            "n_pos_wealth": npos,
            "gini_alive_mean": round(float(np.mean(g_al_pos)), 3) if npos >= 5 and g_al_pos.size else "N/A",
            "gini_all_mean": round(float(np.mean(g_all_pos)), 3) if npos >= 5 and g_all_pos.size else "N/A",
            "agg_goods_share_mean": round(float(np.mean(valid_sg)), 3) if npos >= 5 and valid_sg.size else "N/A",
            "agg_goods_share_n": int(valid_sg.size),
            "gs_ratio_median": round(float(np.median(valid_r)), 2) if valid_r.size else "N/A",
            "gs_ratio_iqr": round(float(np.percentile(valid_r, 75) - np.percentile(valid_r, 25)), 2) if valid_r.size else "N/A",
            "gs_ratio_n": int(valid_r.size),
            "mon_accept_pct": round(float(np.mean(m_acc)), 2),
            "mon_hhi": round(float(np.mean(valid_hhi)), 3) if valid_hhi.size else "N/A",
            "mon_hhi_n": int(valid_hhi.size),
            "mon_agents_pct": round(float(np.mean(m_ag)), 1),
            "mon_persist_pct": round(float(np.mean(valid_per)), 1) if valid_per.size else "N/A",
        })

    with (out_dir / "factorial_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Planned paired contrasts (Survival, Aggregate Goods Share S_G, NC-Acc.)
    contrast_rows: List[Dict[str, Any]] = []
    p_surv, p_acc, p_sg = [], [], []
    sg_valid_idx = []
    for idx, (cname, t_a, t_b) in enumerate(PLANNED_CONTRASTS):
        ra = sorted(by_t[t_a], key=lambda x: int(x["seed"]))
        rb = sorted(by_t[t_b], key=lambda x: int(x["seed"]))
        sa = np.array([float(r["survival_pct"]) for r in ra])
        sb = np.array([float(r["survival_pct"]) for r in rb])
        aa = np.array([float(r["mon_accept_pct"]) for r in ra])
        ab = np.array([float(r["mon_accept_pct"]) for r in rb])
        sga = _compute_sg(ra)
        sgb = _compute_sg(rb)

        ps = paired_wilcoxon_pvalue(sa, sb)
        pa = paired_wilcoxon_pvalue(aa, ab)
        p_surv.append(ps)
        p_acc.append(pa)

        mask_sg = np.isfinite(sga) & np.isfinite(sgb)
        n_sg = int(np.sum(mask_sg))
        if n_sg >= 5:
            diff_sg = sga[mask_sg] - sgb[mask_sg]
            psg = paired_wilcoxon_pvalue(sga, sgb)
            rsg = matched_rank_biserial(sga, sgb)
            p_sg.append(psg)
            sg_valid_idx.append(idx)
            sg_diff_m = round(float(np.mean(diff_sg)), 3)
            sg_diff_ci = round(_ci95(diff_sg), 3)
        else:
            psg, rsg, sg_diff_m, sg_diff_ci = "", "", "", ""

        contrast_rows.append({
            "contrast": cname,
            "cell_a": t_a,
            "cell_b": t_b,
            "surv_diff": round(float(np.mean(sa - sb)), 2),
            "surv_ci95": round(_ci95(sa - sb), 2),
            "surv_rrb": round(matched_rank_biserial(sa, sb), 3),
            "surv_p_holm": 1.0,
            "acc_diff": round(float(np.mean(aa - ab)), 2),
            "acc_ci95": round(_ci95(aa - ab), 2),
            "acc_rrb": round(matched_rank_biserial(aa, ab), 3),
            "acc_p_holm": 1.0,
            "sg_n": n_sg,
            "sg_diff": sg_diff_m,
            "sg_ci95": sg_diff_ci,
            "sg_rrb": round(rsg, 3) if rsg != "" else "",
            "sg_p_holm": "",
        })

    adj_s = holm_bonferroni(p_surv)
    adj_a = holm_bonferroni(p_acc)
    adj_sg = holm_bonferroni(p_sg)
    for i in range(len(contrast_rows)):
        contrast_rows[i]["surv_p_holm"] = f"{adj_s[i]:.3e}"
        contrast_rows[i]["acc_p_holm"] = f"{adj_a[i]:.3e}"
    for k, i in enumerate(sg_valid_idx):
        contrast_rows[i]["sg_p_holm"] = f"{adj_sg[k]:.3e}"

    with (out_dir / "planned_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
        w.writeheader()
        w.writerows(contrast_rows)

    # Exploratory EOD x Local Money Interaction on S_G (46 complete matched seeds across F100, F110, F101, F111)
    r100 = sorted(by_t["F100_Resell_NoDisc_NoMon"], key=lambda x: int(x["seed"]))
    r110 = sorted(by_t["F110_Resell_Disc_NoMon"], key=lambda x: int(x["seed"]))
    r101 = sorted(by_t["F101_Resell_NoDisc_Mon"], key=lambda x: int(x["seed"]))
    r111 = sorted(by_t["F111_Resell_Disc_Mon"], key=lambda x: int(x["seed"]))

    sg100, sg110, sg101, sg111 = _compute_sg(r100), _compute_sg(r110), _compute_sg(r101), _compute_sg(r111)
    eod_nomon = sg110 - sg100
    eod_mon = sg111 - sg101
    mask_complete = np.isfinite(eod_nomon) & np.isfinite(eod_mon)

    # Evaluate all 3 EOD-related tests on the same 46 complete matched seeds and adjust via Holm-Bonferroni (m=3)
    eod_nomon_c = eod_nomon[mask_complete]
    eod_mon_c = eod_mon[mask_complete]
    did_vec = eod_mon_c - eod_nomon_c

    p_eod_nomon = paired_wilcoxon_pvalue(sg110[mask_complete], sg100[mask_complete])
    p_eod_mon = paired_wilcoxon_pvalue(sg111[mask_complete], sg101[mask_complete])
    p_eod_did = paired_wilcoxon_pvalue(eod_mon_c, eod_nomon_c)
    adj_eod = holm_bonferroni([p_eod_nomon, p_eod_mon, p_eod_did])

    interaction_rows = [
        {
            "test": "EOD Effect (No Money: F110 - F100)",
            "n_pairs": int(np.sum(mask_complete)),
            "sg_diff": round(float(np.mean(eod_nomon_c)), 4),
            "sg_ci95": round(_ci95(eod_nomon_c), 4),
            "r_rb": round(matched_rank_biserial(sg110[mask_complete], sg100[mask_complete]), 3),
            "p_raw": f"{p_eod_nomon:.3e}",
            "p_holm_3": f"{adj_eod[0]:.3e}",
        },
        {
            "test": "EOD Effect (With Money: F111 - F101)",
            "n_pairs": int(np.sum(mask_complete)),
            "sg_diff": round(float(np.mean(eod_mon_c)), 4),
            "sg_ci95": round(_ci95(eod_mon_c), 4),
            "r_rb": round(matched_rank_biserial(sg111[mask_complete], sg101[mask_complete]), 3),
            "p_raw": f"{p_eod_mon:.3e}",
            "p_holm_3": f"{adj_eod[1]:.3e}",
        },
        {
            "test": "Interaction (EOD x Money Diff-in-Diff)",
            "n_pairs": int(np.sum(mask_complete)),
            "sg_diff": round(float(np.mean(did_vec)), 4),
            "sg_ci95": round(_ci95(did_vec), 4),
            "r_rb": round(matched_rank_biserial(eod_mon_c, eod_nomon_c), 3),
            "p_raw": f"{p_eod_did:.3e}",
            "p_holm_3": f"{adj_eod[2]:.3e}",
        },
    ]

    with (out_dir / "exploratory_interactions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(interaction_rows[0].keys()))
        w.writeheader()
        w.writerows(interaction_rows)

    # Generate unified paper1_tables.md
    md = [
        "# Paper 1 — Constrained 6-Cell Factorial Results (Synchronized with factorial_summary.csv)",
        "",
        "| Treatment | Surv (%) | n_pos | Gini (Alive) | Gini (All) | Agg. S_G | G/S Med (IQR, n) | NC-Acc. (%) | HHI | Agents (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        npos = int(r["n_pos_wealth"])
        if npos < 5:
            g_al_s = f"N/A (n={npos})"
            g_all_s = f"N/A (n={npos})"
            sg_s = f"N/A (n={npos})"
        else:
            g_al_s = f"{r['gini_alive_mean']:.3f}"
            g_all_s = f"{r['gini_all_mean']:.3f}"
            sg_s = f"{r['agg_goods_share_mean']:.3f}"
        gsr = f"{r['gs_ratio_median']:.2f} ({r['gs_ratio_iqr']:.2f}, {r['gs_ratio_n']})" if r["gs_ratio_median"] not in ("", "N/A") else f"N/A ({r['gs_ratio_n']})"
        hhi_s = f"{r['mon_hhi']:.3f}" if r["mon_hhi"] not in ("", "N/A") else "N/A"
        md.append(
            f"| {r['treatment']} | {r['surv_mean']:.1f} ± {r['surv_sd']:.1f} | {npos} | {g_al_s} | {g_all_s} | "
            f"{sg_s} | {gsr} | {r['mon_accept_pct']:.1f}% | {hhi_s} | {r['mon_agents_pct']:.1f}% |"
        )
    md += [
        "",
        "## Planned Paired Contrasts (50 Matched Seeds, Wilcoxon + Matched Rank-Biserial r_rb + Holm-Bonferroni)",
        "",
        "| Contrast | Δ Surv (95% CI) | r_rb | p_Holm | Δ NC-Acc. (95% CI) | p_Holm | Δ S_G (95% CI, n) | p_Holm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in contrast_rows:
        if c["sg_diff"] != "":
            sg_c = f"{c['sg_diff']:+.3f} (±{c['sg_ci95']:.3f}, {c['sg_n']})"
            sg_p = _fmt_p(c["sg_p_holm"])
        else:
            sg_c = f"N/A (n={c['sg_n']})"
            sg_p = "N/A"
        md.append(
            f"| {c['contrast']} | {c['surv_diff']:+.1f} (±{c['surv_ci95']:.1f}) | {c['surv_rrb']:+.2f} | {_fmt_p(c['surv_p_holm'])} | "
            f"{c['acc_diff']:+.2f} (±{c['acc_ci95']:.2f}) | {_fmt_p(c['acc_p_holm'])} | {sg_c} | {sg_p} |"
        )

    md += [
        "",
        "## Additional Exploratory Analysis: EOD x Local Money Interaction on Aggregate Goods Share (S_G)",
        "",
        "| Test | n_pairs | Δ S_G (95% CI) | r_rb | p_raw | p_Holm (3 tests) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ir in interaction_rows:
        md.append(
            f"| {ir['test']} | {ir['n_pairs']} | {ir['sg_diff']:+.4f} (±{ir['sg_ci95']:.4f}) | {ir['r_rb']:+.3f} | {ir['p_raw']} | {ir['p_holm_3']} |"
        )

    (out_dir / "paper1_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("Recomputed summary, contrasts, exploratory interaction, & Markdown tables:")
    for r in summary_rows:
        print(f"  {r['treatment']}: Surv={r['surv_mean']}±{r['surv_sd']}, n_pos={r['n_pos_wealth']}, Gini_all={r['gini_all_mean']}, S_G={r['agg_goods_share_mean']}, HHI={r['mon_hhi'] or 'N/A'}")
    for ir in interaction_rows:
        print(f"  {ir['test']}: dSG={ir['sg_diff']:+.4f} (±{ir['sg_ci95']:.4f}), n={ir['n_pairs']}, r_rb={ir['r_rb']:+.3f}, p_raw={ir['p_raw']}, p_Holm={ir['p_holm_3']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="outputs/paper1_study")
    args = parser.parse_args()
    recompute_from_dir(Path(args.out_dir))


if __name__ == "__main__":
    main()
