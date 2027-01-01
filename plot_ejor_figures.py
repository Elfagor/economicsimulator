"""Generate 300-DPI EJOR-compliant figures (Figure_1.png, Figure_2.png) without internal titles."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _draw_centered(d: ImageDraw.ImageDraw, x: float, y: float, text: str, font: Any, fill=(20, 20, 20)) -> None:
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text((x - tw / 2, y - th / 2), text, font=font, fill=fill)


ARCH_ORDER = [
    "decentralized_reactive",
    "decentralized_adaptive",
    "undamped_feedback",
    "decentralized_feedback",
    "centralized_benchmark",
]
ARCH_LABELS = {
    "decentralized_reactive": "Reactive",
    "decentralized_adaptive": "Adaptive",
    "undamped_feedback": "Undamped FB",
    "decentralized_feedback": "Damped FB (Ours)",
    "centralized_benchmark": "Centralized",
}
ARCH_COLORS = {
    "decentralized_reactive": (130, 145, 160),
    "decentralized_adaptive": (70, 130, 180),
    "undamped_feedback": (215, 120, 55),
    "decentralized_feedback": (35, 150, 105),
    "centralized_benchmark": (55, 75, 120),
}
SCEN_ORDER = [
    "Baseline_Tight",
    "Famine_Pulse_4d",
    "Tech_Disruption",
    "Link_Failure_75",
    "Node_Outage_40",
]
SCEN_LABELS = {
    "Baseline_Tight": "Baseline\n(Tight)",
    "Famine_Pulse_4d": "Famine\n(4d, -75%)",
    "Tech_Disruption": "Productivity\nShock (3x)",
    "Link_Failure_75": "Link Failure\n(-75%)",
    "Node_Outage_40": "Capacity\nOutage (-40%)",
}


def make_figure1(sum_rows: List[Dict[str, str]], out_dirs: List[Path]) -> None:
    W, H = 2400, 1120
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_sub = _load_font(28, bold=True)
    f_axis = _load_font(22, bold=False)
    f_lbl = _load_font(20, bold=False)
    f_val = _load_font(17, bold=True)

    # --- Panel (a): Final Viability / Survival Rate (%) ---
    ax1 = (130, 95, 1160, 860)
    d.rectangle(ax1, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax1[0] + ax1[2]) / 2, 55, "(a) Final Population Survival (%)", f_sub)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = ax1[3] - (yv / 100.0) * (ax1[3] - ax1[1])
        d.line([(ax1[0], py), (ax1[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax1[0] - 65, py - 12), f"{yv}%", font=f_axis, fill=(60, 60, 60))

    n_sc = len(SCEN_ORDER)
    n_ar = len(ARCH_ORDER)
    grp_w = (ax1[2] - ax1[0]) / n_sc
    bw = grp_w * 0.16

    for i, sc in enumerate(SCEN_ORDER):
        gx = ax1[0] + (i + 0.5) * grp_w
        _draw_centered(d, gx, ax1[3] + 45, SCEN_LABELS[sc], f_lbl)
        for j, arch in enumerate(ARCH_ORDER):
            r = next(x for x in sum_rows if x["scenario"] == sc and x["architecture"] == arch)
            val = float(r["surv_mean"])
            sd = float(r["surv_sd"])
            cx = gx + (j - (n_ar - 1) / 2.0) * (bw + 3)
            y_top = ax1[3] - (val / 100.0) * (ax1[3] - ax1[1])
            d.rectangle([cx - bw / 2, y_top, cx + bw / 2, ax1[3]], fill=ARCH_COLORS[arch], outline=(30, 30, 30), width=1)
            y_hi = max(ax1[1], ax1[3] - (min(100.0, val + sd) / 100.0) * (ax1[3] - ax1[1]))
            y_lo = min(ax1[3], ax1[3] - (max(0.0, val - sd) / 100.0) * (ax1[3] - ax1[1]))
            d.line([(cx, y_lo), (cx, y_hi)], fill=(20, 20, 20), width=2)
            d.line([(cx - 4, y_hi), (cx + 4, y_hi)], fill=(20, 20, 20), width=2)
            d.line([(cx - 4, y_lo), (cx + 4, y_lo)], fill=(20, 20, 20), width=2)

    # --- Panel (b): Mean Spatial Price Consensus Error (CV) ---
    ax2 = (1300, 95, 2330, 860)
    d.rectangle(ax2, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax2[0] + ax2[2]) / 2, 55, "(b) Spatial Price Consensus Error (Mean CV)", f_sub)

    max_cv = 0.50
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        py = ax2[3] - (yv / max_cv) * (ax2[3] - ax2[1])
        d.line([(ax2[0], py), (ax2[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax2[0] - 58, py - 12), f"{yv:.1f}", font=f_axis, fill=(60, 60, 60))

    for i, sc in enumerate(SCEN_ORDER):
        gx = ax2[0] + (i + 0.5) * grp_w
        _draw_centered(d, gx, ax2[3] + 45, SCEN_LABELS[sc], f_lbl)
        for j, arch in enumerate(ARCH_ORDER):
            r = next(x for x in sum_rows if x["scenario"] == sc and x["architecture"] == arch)
            val = float(r["cv_mean"])
            cx = gx + (j - (n_ar - 1) / 2.0) * (bw + 3)
            y_top = ax2[3] - (min(max_cv, val) / max_cv) * (ax2[3] - ax2[1])
            d.rectangle([cx - bw / 2, y_top, cx + bw / 2, ax2[3]], fill=ARCH_COLORS[arch], outline=(30, 30, 30), width=1)
            if arch == "undamped_feedback":
                _draw_centered(d, cx, y_top - 14, f"{val:.2f}", f_val, fill=(175, 65, 15))

    # Shared Legend at bottom
    lx = 340
    ly = 990
    for arch in ARCH_ORDER:
        d.rectangle([lx, ly, lx + 28, ly + 22], fill=ARCH_COLORS[arch], outline=(30, 30, 30), width=2)
        d.text((lx + 38, ly - 2), ARCH_LABELS[arch], font=f_axis, fill=(20, 20, 20))
        lx += 360

    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        img.save(od / "Figure_1.png", dpi=(300, 300))


def make_figure2(sc_rows: List[Dict[str, str]], out_dirs: List[Path]) -> None:
    W, H = 2400, 1080
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_sub = _load_font(28, bold=True)
    f_axis = _load_font(22, bold=False)
    f_lbl = _load_font(20, bold=False)
    f_val = _load_font(20, bold=True)

    ns = [30, 60, 120, 200]
    archs = ["decentralized_reactive", "decentralized_feedback", "centralized_benchmark"]

    # --- Panel (a): Viability vs Population Size N ---
    ax1 = (130, 95, 1140, 860)
    d.rectangle(ax1, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax1[0] + ax1[2]) / 2, 55, "(a) Final Population Survival (%) vs. Network Scale N", f_sub)

    for yv in [40, 60, 80, 100]:
        py = ax1[3] - ((yv - 40) / 60.0) * (ax1[3] - ax1[1])
        d.line([(ax1[0], py), (ax1[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax1[0] - 65, py - 12), f"{yv}%", font=f_axis, fill=(60, 60, 60))

    step_x = (ax1[2] - ax1[0]) / (len(ns) + 0.5)
    xs = [ax1[0] + (i + 0.75) * step_x for i in range(len(ns))]
    for i, n_ag in enumerate(ns):
        _draw_centered(d, xs[i], ax1[3] + 35, f"N={n_ag}", f_axis)

    for arch in archs:
        pts: List[Tuple[float, float]] = []
        for i, n_ag in enumerate(ns):
            r = next(x for x in sc_rows if int(x["num_agents"]) == n_ag and x["architecture"] == arch)
            val = float(r["surv_mean"])
            py = ax1[3] - ((val - 40) / 60.0) * (ax1[3] - ax1[1])
            pts.append((xs[i], py))
        d.line(pts, fill=ARCH_COLORS[arch], width=5)
        for px, py in pts:
            d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=ARCH_COLORS[arch], outline=(20, 20, 20), width=2)

    # --- Panel (b): Communication Overhead (Log10 Messages) ---
    ax2 = (1300, 95, 2310, 860)
    d.rectangle(ax2, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax2[0] + ax2[2]) / 2, 55, "(b) Nominal Query-Load Proxy (Log Scale)", f_sub)

    # Log10 range [4.5, 8.0] -> 10^5 to 10^8
    min_l, max_l = 4.5, 8.0
    for lv, lbl in [(5, "10^5"), (6, "10^6"), (7, "10^7"), (8, "10^8")]:
        py = ax2[3] - ((lv - min_l) / (max_l - min_l)) * (ax2[3] - ax2[1])
        d.line([(ax2[0], py), (ax2[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax2[0] - 68, py - 12), lbl, font=f_axis, fill=(60, 60, 60))

    step_x2 = (ax2[2] - ax2[0]) / (len(ns) + 0.5)
    xs2 = [ax2[0] + (i + 0.75) * step_x2 for i in range(len(ns))]
    for i, n_ag in enumerate(ns):
        _draw_centered(d, xs2[i], ax2[3] + 35, f"N={n_ag}", f_axis)

    for arch in archs:
        pts2: List[Tuple[float, float]] = []
        for i, n_ag in enumerate(ns):
            r = next(x for x in sc_rows if int(x["num_agents"]) == n_ag and x["architecture"] == arch)
            msgs = float(r["msgs_mean"])
            lv = math.log10(max(1.0, msgs))
            py = ax2[3] - ((lv - min_l) / (max_l - min_l)) * (ax2[3] - ax2[1])
            pts2.append((xs2[i], py))
        d.line(pts2, fill=ARCH_COLORS[arch], width=5)
        for px, py in pts2:
            d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=ARCH_COLORS[arch], outline=(20, 20, 20), width=2)

    n_max = ns[-1]
    m_fb = float(next(x for x in sc_rows if int(x["num_agents"]) == n_max and x["architecture"] == "decentralized_feedback")["msgs_mean"])
    m_ce = float(next(x for x in sc_rows if int(x["num_agents"]) == n_max and x["architecture"] == "centralized_benchmark")["msgs_mean"])
    ratio_max = m_ce / max(1.0, m_fb)
    _draw_centered(d, xs2[-1] - 125, pts2[-1][1] + 225, f"{ratio_max:.1f}x lower query proxy (N={n_max})", f_val, fill=(25, 115, 75))

    # Shared Legend at bottom
    lx = 620
    ly = 970
    for arch in archs:
        d.rectangle([lx, ly, lx + 28, ly + 22], fill=ARCH_COLORS[arch], outline=(30, 30, 30), width=2)
        d.text((lx + 38, ly - 2), ARCH_LABELS[arch], font=f_axis, fill=(20, 20, 20))
        lx += 410

    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        img.save(od / "Figure_2.png", dpi=(300, 300))


def make_figure3(traj_rows: List[Dict[str, str]], out_dirs: List[Path]) -> None:
    W, H = 2400, 1080
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_sub = _load_font(28, bold=True)
    f_axis = _load_font(22, bold=False)
    f_val = _load_font(20, bold=True)

    archs = ["decentralized_reactive", "undamped_feedback", "decentralized_feedback", "centralized_benchmark"]
    max_step = 959

    # --- Panel (a): Viability Trajectory (%) under Famine Pulse ---
    ax1 = (130, 95, 1140, 860)
    x_sh0 = ax1[0] + (240 / max_step) * (ax1[2] - ax1[0])
    x_sh1 = ax1[0] + (336 / max_step) * (ax1[2] - ax1[0])
    d.rectangle([x_sh0, ax1[1], x_sh1, ax1[3]], fill=(255, 235, 230))
    d.rectangle(ax1, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax1[0] + ax1[2]) / 2, 55, "(a) Survival Trajectory (%) under 4-Day Famine", f_sub)
    _draw_centered(d, (x_sh0 + x_sh1) / 2, (ax1[1] + ax1[3]) / 2, "Famine", f_val, fill=(180, 50, 40))

    for yv in [0, 20, 40, 60, 80, 100]:
        py = ax1[3] - (yv / 100.0) * (ax1[3] - ax1[1])
        d.line([(ax1[0], py), (ax1[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax1[0] - 65, py - 12), f"{yv}%", font=f_axis, fill=(60, 60, 60))
    for day in [0, 10, 20, 30, 40]:
        px = ax1[0] + ((day * 24) / 960.0) * (ax1[2] - ax1[0])
        _draw_centered(d, px, ax1[3] + 35, f"D{day}", f_axis)

    for arch in archs:
        sub = [r for r in traj_rows if r["architecture"] == arch]
        pts = [
            (
                ax1[0] + (int(r["step"]) / max_step) * (ax1[2] - ax1[0]),
                ax1[3] - (float(r["surv_mean"]) / 100.0) * (ax1[3] - ax1[1]),
            )
            for r in sub[::4]
        ]
        if len(pts) >= 2:
            d.line(pts, fill=ARCH_COLORS[arch], width=4)

    # --- Panel (b): Price Consensus CV Trajectory ---
    ax2 = (1300, 95, 2310, 860)
    x2_sh0 = ax2[0] + (240 / max_step) * (ax2[2] - ax2[0])
    x2_sh1 = ax2[0] + (336 / max_step) * (ax2[2] - ax2[0])
    d.rectangle([x2_sh0, ax2[1], x2_sh1, ax2[3]], fill=(255, 235, 230))
    d.rectangle(ax2, outline=(180, 180, 180), width=2)
    _draw_centered(d, (ax2[0] + ax2[2]) / 2, 55, "(b) Spatial Price Consensus Error (CV) Trajectory", f_sub)
    _draw_centered(d, (x2_sh0 + x2_sh1) / 2, ax2[1] + 25, "Famine", f_val, fill=(180, 50, 40))

    max_cv = 0.85
    for yv in [0.0, 0.25, 0.50, 0.75, 0.85]:
        py = ax2[3] - (yv / max_cv) * (ax2[3] - ax2[1])
        d.line([(ax2[0], py), (ax2[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax2[0] - 64, py - 12), f"{yv:.2f}", font=f_axis, fill=(60, 60, 60))
    for day in [0, 10, 20, 30, 40]:
        px = ax2[0] + ((day * 24) / 960.0) * (ax2[2] - ax2[0])
        _draw_centered(d, px, ax2[3] + 35, f"D{day}", f_axis)

    for arch in archs:
        sub = [r for r in traj_rows if r["architecture"] == arch and r["cv_mean"] not in ("", "nan", "NaN")]
        pts2 = [
            (
                ax2[0] + (int(r["step"]) / max_step) * (ax2[2] - ax2[0]),
                ax2[3] - (min(max_cv, float(r["cv_mean"])) / max_cv) * (ax2[3] - ax2[1]),
            )
            for r in sub[::4]
        ]
        if len(pts2) >= 2:
            d.line(pts2, fill=ARCH_COLORS[arch], width=4)

    lx = 480
    ly = 970
    for arch in archs:
        d.rectangle([lx, ly, lx + 28, ly + 22], fill=ARCH_COLORS[arch], outline=(30, 30, 30), width=2)
        d.text((lx + 38, ly - 2), ARCH_LABELS[arch], font=f_axis, fill=(20, 20, 20))
        lx += 390

    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        img.save(od / "Figure_3.png", dpi=(300, 300))


def main(data_dir: Path | str = Path("outputs/ejor_study/assembled")) -> None:
    study = Path(data_dir)
    sum_rows = list(csv.DictReader(open(study / "ejor_main_summary.csv", encoding="utf-8")))
    sc_rows = list(csv.DictReader(open(study / "ejor_scalability_summary.csv", encoding="utf-8")))
    out_dirs = [Path("outputs/ejor_study/figures"), Path("paper/EJOR/submission")]
    make_figure1(sum_rows, out_dirs)
    make_figure2(sc_rows, out_dirs)
    traj_path = study / "ejor_famine_trajectories.csv"
    if traj_path.exists():
        traj_rows = list(csv.DictReader(open(traj_path, encoding="utf-8")))
        make_figure3(traj_rows, out_dirs)
    print(f"Generated EJOR figures from {study} into outputs/ejor_study/figures and paper/EJOR/submission")


if __name__ == "__main__":
    main()
