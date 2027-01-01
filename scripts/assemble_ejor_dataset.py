"""Assemble, validate, and fingerprint the final EJOR experimental dataset.

Verifies record counts, seed completeness, absence of duplicates, and regenerates
all derived statistical summaries and MANIFEST.json SHA256 hashes without mutating
raw simulation records in-place.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import compute_ejor_stats
import plot_ejor_figures
import recompute_paper1_stats as rps
import scripts.recompute_all_ejor_tables as rat

OUT_DIR = ROOT / "outputs" / "ejor_study"
T_CRIT_29 = 2.045229642132703  # Student-t 0.975 quantile for df = 29


def _write_statistical_audit(main_rows: list[dict[str, str]], out_dir: Path) -> None:
    scens = ["Baseline_Tight", "Famine_Pulse_4d", "Tech_Disruption", "Link_Failure_75", "Node_Outage_40"]
    archs = ("decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "centralized_benchmark")
    rng = np.random.default_rng(42)
    audit_rows = []
    for sc in scens:
        fb = np.array([
            float(r["survival_final_pct"])
            for r in sorted([x for x in main_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))
        ])
        raw_ps = []
        tmp = []
        for ar in archs:
            ot = np.array([
                float(r["survival_final_pct"])
                for r in sorted([x for x in main_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))
            ])
            d = fb - ot
            nz = d[np.abs(d) > 1e-12]
            n_zeros = int(len(d) - len(nz))
            _, counts = np.unique(np.abs(nz), return_counts=True)
            n_tie_groups = int(np.sum(counts > 1))
            p_raw = rps.paired_wilcoxon_pvalue(fb, ot)
            raw_ps.append(p_raw)
            sd = float(np.std(d, ddof=1))
            se = sd / np.sqrt(len(d))
            idx = rng.integers(0, len(d), size=(10000, len(d)))
            bmeans = d[idx].mean(axis=1)
            blo, bhi = np.percentile(bmeans, [2.5, 97.5])
            tmp.append({
                "scenario": sc,
                "contrast": f"decentralized_feedback vs {ar}",
                "n_pairs": len(d),
                "n_nonzero": int(len(nz)),
                "n_zeros": n_zeros,
                "n_tie_groups": n_tie_groups,
                "method": "scipy_asymptotic" if rps._sp_stats is not None else "asymptotic_tie_continuity0.5",
                "mean_diff_pp": round(float(np.mean(d)), 4),
                "ci95_normal_halfwidth": round(1.96 * se, 4),
                "ci95_t_halfwidth": round(T_CRIT_29 * se, 4),
                "boot_reps": 10000,
                "boot_seed": 42,
                "boot95_lo": round(float(blo), 4),
                "boot95_hi": round(float(bhi), 4),
                "p_raw": f"{p_raw:.6e}",
            })
        for row, ph in zip(tmp, rps.holm_bonferroni(raw_ps)):
            row["p_holm"] = f"{ph:.6e}"
            audit_rows.append(row)

    with open(out_dir / "ejor_statistical_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)


def _merge_corrected(
    base_rows: list[dict[str, str]],
    corr_path: Path,
    key_fn: Any,
    expected_count: int | None = None,
) -> tuple[list[dict[str, str]], int]:
    if not corr_path.exists():
        return base_rows, 0
    corr_rows = list(csv.DictReader(open(corr_path, encoding="utf-8")))
    corr_keys = [key_fn(r) for r in corr_rows]
    assert len(set(corr_keys)) == len(corr_keys), f"Duplicate keys in {corr_path.name}"
    corr_map = dict(zip(corr_keys, corr_rows))
    base_keys = {key_fn(r) for r in base_rows}
    missing = set(corr_map) - base_keys
    assert not missing, f"Corrected keys missing from original dataset in {corr_path.name}: {len(missing)}"
    merged = []
    replaced = 0
    for r in base_rows:
        k = key_fn(r)
        if k in corr_map:
            merged.append(corr_map[k])
            replaced += 1
        else:
            merged.append(r)
    if expected_count is not None:
        assert replaced == expected_count, f"Expected {expected_count} replacements in {corr_path.name}, got {replaced}"
    return merged, replaced


def main(require_corrected: bool = False) -> None:
    raw_corr = OUT_DIR / "raw_corrected"
    assembled_dir = OUT_DIR / "assembled"
    assembled_dir.mkdir(parents=True, exist_ok=True)

    main_rows = list(csv.DictReader(open(OUT_DIR / "ejor_main_raw.csv", encoding="utf-8")))
    scale_rows = list(csv.DictReader(open(OUT_DIR / "ejor_scalability_raw.csv", encoding="utf-8")))
    rev_rows = list(csv.DictReader(open(OUT_DIR / "ejor_revision_raw.csv", encoding="utf-8")))
    sens_rows = list(csv.DictReader(open(OUT_DIR / "ejor_controller_sensitivity.csv", encoding="utf-8")))
    traj_rows = list(csv.DictReader(open(OUT_DIR / "ejor_famine_trajectories.csv", encoding="utf-8")))

    has_corr_dir = raw_corr.exists()
    enforce_corr = require_corrected or has_corr_dir
    if enforce_corr:
        for req_name in (
            "ejor_main_raw.csv",
            "ejor_revision_raw.csv",
            "ejor_famine_trajectories.csv",
            "ejor_controller_sensitivity.csv",
        ):
            assert (raw_corr / req_name).exists(), f"Missing corrected file in {raw_corr}: {req_name}"

    main_rows, n_m_corr = _merge_corrected(
        main_rows,
        raw_corr / "ejor_main_raw.csv",
        lambda r: (r["scenario"], r["architecture"], int(r["seed"])),
        expected_count=300 if enforce_corr else None,
    )
    rev_rows, n_r_corr = _merge_corrected(
        rev_rows,
        raw_corr / "ejor_revision_raw.csv",
        lambda r: (r["campaign"], r["scenario"], r["arm"], int(r["seed"])),
        expected_count=180 if enforce_corr else None,
    )
    traj_rows, n_t_corr = _merge_corrected(
        traj_rows,
        raw_corr / "ejor_famine_trajectories.csv",
        lambda r: (int(r["step"]), r["architecture"]),
        expected_count=2880 if enforce_corr else None,
    )
    if (raw_corr / "ejor_controller_sensitivity.csv").exists():
        sens_rows = list(csv.DictReader(open(raw_corr / "ejor_controller_sensitivity.csv", encoding="utf-8")))
        n_s_corr = len(sens_rows)
        assert n_s_corr == 90, f"Expected 90 rows in corrected ejor_controller_sensitivity.csv, got {n_s_corr}"
    else:
        n_s_corr = 0

    for r in main_rows:
        v_raw = r.get("recovery_time_hours", "")
        if r["scenario"] == "Baseline_Tight":
            r["recovery_status"] = "no_shock"
        elif r["scenario"] == "Node_Outage_40" and r.get("recovery_status") in ("observed", "censored"):
            pass
        elif v_raw in ("", "nan", "NaN"):
            r["recovery_time_hours"] = "nan"
            r["recovery_status"] = "censored"
        elif float(v_raw) == 0.0:
            r["recovery_status"] = "immediate_threshold_met_legacy"
        else:
            r["recovery_status"] = "observed_legacy"

    # Import and validate order-sensitivity raw dataset into assembled/
    ord_src = OUT_DIR / "ejor_order_sensitivity.csv"
    if not ord_src.exists() and (assembled_dir / "ejor_order_sensitivity.csv").exists():
        ord_src = assembled_dir / "ejor_order_sensitivity.csv"
    if not ord_src.exists():
        raise FileNotFoundError("Required dataset missing: ejor_order_sensitivity.csv")
    with open(ord_src, encoding="utf-8") as fh:
        ord_rows = list(csv.DictReader(fh))
    req_cols = {"order_mode", "seed", "survival_final_pct", "mean_consensus_cv", "switches"}
    assert ord_rows and req_cols.issubset(ord_rows[0].keys()), "Malformed ejor_order_sensitivity.csv schema"
    assert len(ord_rows) == 30, f"Expected 30 rows in ejor_order_sensitivity.csv, got {len(ord_rows)}"
    expected_modes = {"forward", "reverse", "random_per_step"}
    expected_seeds = set(range(100, 110))
    assert {r["order_mode"] for r in ord_rows} == expected_modes, "Missing order modes in ejor_order_sensitivity.csv"
    for mode in expected_modes:
        m_seeds = {int(r["seed"]) for r in ord_rows if r["order_mode"] == mode}
        assert m_seeds == expected_seeds, f"Seed mismatch in ejor_order_sensitivity.csv for mode={mode}"
    with open(assembled_dir / "ejor_order_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ord_rows[0].keys()))
        w.writeheader()
        w.writerows(ord_rows)

    for fname, rows in (
        ("ejor_main_raw.csv", main_rows),
        ("ejor_scalability_raw.csv", scale_rows),
        ("ejor_revision_raw.csv", rev_rows),
        ("ejor_controller_sensitivity.csv", sens_rows),
        ("ejor_famine_trajectories.csv", traj_rows),
    ):
        fields = list(rows[0].keys())
        with open(assembled_dir / fname, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    assert len(main_rows) == 750, f"Expected 750 main rows, got {len(main_rows)}"
    assert len(scale_rows) == 120, f"Expected 120 scalability rows, got {len(scale_rows)}"
    assert len(rev_rows) == 390, f"Expected 390 revision rows, got {len(rev_rows)}"
    assert len(sens_rows) == 90, f"Expected 90 sensitivity rows, got {len(sens_rows)}"
    assert len(traj_rows) == 3840, f"Expected 3840 trajectory rows, got {len(traj_rows)}"

    main_keys = {(r["scenario"], r["architecture"], int(r["seed"])) for r in main_rows}
    assert len(main_keys) == 750, "Duplicate (scenario, architecture, seed) keys in ejor_main_raw.csv"

    scale_keys = {(int(r["num_agents"]), r["architecture"], int(r["seed"])) for r in scale_rows}
    assert len(scale_keys) == 120, "Duplicate keys in ejor_scalability_raw.csv"

    rev_keys = {(r["campaign"], r["scenario"], r["arm"], int(r["seed"])) for r in rev_rows}
    assert len(rev_keys) == 390, "Duplicate keys in ejor_revision_raw.csv"

    # Explicit seed-set equality checks across all paired comparisons
    expected_30 = set(range(100, 130))
    for sc in {r["scenario"] for r in main_rows}:
        for ar in {r["architecture"] for r in main_rows}:
            seeds = {int(r["seed"]) for r in main_rows if r["scenario"] == sc and r["architecture"] == ar}
            assert seeds == expected_30, f"Seed mismatch in main_raw for ({sc}, {ar})"
    expected_10 = set(range(200, 210))
    for n_ag in {int(r["num_agents"]) for r in scale_rows}:
        for ar in {r["architecture"] for r in scale_rows}:
            seeds = {int(r["seed"]) for r in scale_rows if int(r["num_agents"]) == n_ag and r["architecture"] == ar}
            assert seeds == expected_10, f"Seed mismatch in scalability_raw for (N={n_ag}, {ar})"
    for camp, sc, arm in {(r["campaign"], r["scenario"], r["arm"]) for r in rev_rows}:
        seeds = {int(r["seed"]) for r in rev_rows if r["campaign"] == camp and r["scenario"] == sc and r["arm"] == arm}
        assert seeds == expected_30, f"Seed mismatch in revision_raw for ({camp}, {sc}, {arm})"

    compute_ejor_stats.main(data_dir=assembled_dir)
    rat.main(data_dir=assembled_dir)
    _write_statistical_audit(main_rows, assembled_dir)
    # Keep ejor_scipy_validation.csv synchronized with ejor_statistical_audit.csv
    scipy_val_path = assembled_dir / "ejor_scipy_validation.csv"
    if rps._sp_stats is not None:
        scens = ["Baseline_Tight", "Famine_Pulse_4d", "Tech_Disruption", "Link_Failure_75", "Node_Outage_40"]
        archs = ("decentralized_reactive", "decentralized_adaptive", "undamped_feedback", "centralized_benchmark")
        audit_rows = list(csv.DictReader(open(assembled_dir / "ejor_statistical_audit.csv", encoding="utf-8")))
        val_rows = []
        for sc in scens:
            fb = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in main_rows if x["scenario"] == sc and x["architecture"] == "decentralized_feedback"], key=lambda z: int(z["seed"]))])
            sp_res = []
            for ar in archs:
                ot = np.array([float(r["survival_final_pct"]) for r in sorted([x for x in main_rows if x["scenario"] == sc and x["architecture"] == ar], key=lambda z: int(z["seed"]))])
                res = rps._sp_stats.wilcoxon(fb, ot, alternative="two-sided", zero_method="wilcox", correction=True, method="approx")
                sp_res.append((ar, float(res.statistic), float(res.pvalue)))
            sp_holms = rps.holm_bonferroni([x[2] for x in sp_res])
            for (ar, w_stat, sp_p), sp_h in zip(sp_res, sp_holms):
                au = next(r for r in audit_rows if r["scenario"] == sc and r["contrast"] == f"decentralized_feedback vs {ar}")
                val_rows.append({
                    "scenario": sc,
                    "contrast": f"decentralized_feedback vs {ar}",
                    "n_pairs": au["n_pairs"],
                    "n_zeros": au["n_zeros"],
                    "n_tie_groups": au["n_tie_groups"],
                    "scipy_W": f"{w_stat:.4f}",
                    "scipy_p_raw": f"{sp_p:.6e}",
                    "audit_p_raw": au["p_raw"],
                    "abs_diff_p_raw": f"{abs(sp_p - float(au['p_raw'])):.3e}",
                    "scipy_p_holm": f"{sp_h:.6e}",
                    "audit_p_holm": au["p_holm"],
                    "abs_diff_p_holm": f"{abs(sp_h - float(au['p_holm'])):.3e}",
                })
        with open(scipy_val_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(val_rows[0].keys()))
            w.writeheader()
            w.writerows(val_rows)
    elif scipy_val_path.exists():
        audit_map = {(r["scenario"], r["contrast"]): (r["p_raw"], r["p_holm"]) for r in csv.DictReader(open(assembled_dir / "ejor_statistical_audit.csv", encoding="utf-8"))}
        for vr in csv.DictReader(open(scipy_val_path, encoding="utf-8")):
            au_p, au_h = audit_map[(vr["scenario"], vr["contrast"])]
            assert vr["audit_p_raw"] == au_p and vr["audit_p_holm"] == au_h, (
                f"Stale ejor_scipy_validation.csv for {vr['scenario']} {vr['contrast']}; re-run with SciPy environment"
            )
    plot_ejor_figures.main(data_dir=assembled_dir)

    try:
        import scipy
        scipy_ver = scipy.__version__
    except Exception:
        scipy_ver = "not_installed_uses_recompute_paper1_stats_asymptotic_tie_continuity0.5"

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_commit = "unknown"

    manifest = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy_ver,
        "wilcoxon_implementation": "scipy.stats.wilcoxon(method='asymptotic')" if rps._sp_stats is not None else "recompute_paper1_stats.paired_wilcoxon_pvalue (asymptotic normal with tie correction and 0.5 continuity correction)",
        "consumption_mode": "continuous_and_eod",
        "source_mode": "merged_raw_corrected" if has_corr_dir else "post_fix_consolidated_base",
        "source_note": (
            "Merged raw_corrected/ overrides into base datasets."
            if has_corr_dir
            else "Base CSVs in outputs/ejor_study/ already incorporate the post-SupplyShock-fix re-runs (no separate raw_corrected/ override directory present)."
        ),
        "replacements": {
            "main": n_m_corr,
            "revision": n_r_corr,
            "trajectories": n_t_corr,
            "sensitivity": n_s_corr,
        },
        "git_commit": git_commit,
        "counts": {
            "main_raw": len(main_rows),
            "scalability_raw": len(scale_rows),
            "revision_raw": len(rev_rows),
            "sensitivity": len(sens_rows),
            "trajectories": len(traj_rows),
        },
        "input_files": {},
        "files": {},
        "figures": {},
    }
    for name in (
        "ejor_main_raw.csv",
        "ejor_scalability_raw.csv",
        "ejor_revision_raw.csv",
        "ejor_controller_sensitivity.csv",
        "ejor_famine_trajectories.csv",
        "ejor_order_sensitivity.csv",
    ):
        ip = OUT_DIR / name
        if ip.exists():
            manifest["input_files"][name] = {
                "bytes": ip.stat().st_size,
                "sha256": hashlib.sha256(ip.read_bytes()).hexdigest(),
            }
    if ord_rows:
        manifest["counts"]["order_sensitivity"] = len(ord_rows)
    for p in sorted(assembled_dir.glob("*.csv")) + sorted(assembled_dir.glob("*.txt")):
        manifest["files"][p.name] = {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    for fig_name in ("Figure_1.png", "Figure_2.png", "Figure_3.png"):
        fp = ROOT / "paper" / "EJOR" / "submission" / fig_name
        if fp.exists():
            manifest["figures"][fig_name] = {
                "bytes": fp.stat().st_size,
                "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            }
    (assembled_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Remove stale root-level derived duplicates so assembled/ is the sole authoritative source
    for stale in (
        "ejor_main_summary.csv",
        "ejor_contrasts.csv",
        "ejor_scalability_summary.csv",
        "ejor_harmonized_stats.txt",
        "ejor_statistical_audit.csv",
        "MANIFEST.json",
    ):
        sp = OUT_DIR / stale
        if sp.exists():
            sp.unlink()
    print(f"Dataset validation passed (0 duplicates; replacements: main={n_m_corr}, rev={n_r_corr}, traj={n_t_corr}, sens={n_s_corr}) -> {assembled_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble and validate the final EJOR dataset.")
    parser.add_argument(
        "--require-corrected",
        action="store_true",
        help="Fail if outputs/ejor_study/raw_corrected/ or any expected corrected file/count is missing.",
    )
    args = parser.parse_args()
    main(require_corrected=args.require_corrected)
