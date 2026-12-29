"""Generate publication-grade 300-DPI PNG and PDF figures for Paper 1 using Pillow."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "calibrib.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "calibri.ttf"]
    )
    for name in candidates:
        for base in [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]:
            p = base / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _read_summary(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


SHORT_LABELS = {
    "F000_NoResell_NoDisc_NoMon": "F000\nNoResell\nNoDisc",
    "F010_NoResell_Disc_NoMon":   "F010\nNoResell\nEOD Disc",
    "F100_Resell_NoDisc_NoMon":   "F100\nResell\nNoDisc",
    "F110_Resell_Disc_NoMon":     "F110\nResell\nEOD Disc",
    "F101_Resell_NoDisc_Mon":     "F101\nResell+Mon\nNoDisc",
    "F111_Resell_Disc_Mon":       "F111\nResell+Mon\nEOD Disc",
}


def _draw_text_centered(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill=(25, 25, 25)) -> None:
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center")
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.multiline_text((cx - w / 2, cy - h / 2), text, font=font, fill=fill, align="center")


def make_fig1(rows: List[Dict[str, str]], out_dir: Path) -> None:
    """Figure 1: (A) Survival Rate (Mean +/- SD) and (B) Survivorship Bias: Gini_alive vs Gini_all."""
    W, H = 2400, 1080
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_title = _load_font(34, bold=True)
    f_sub = _load_font(28, bold=True)
    f_axis = _load_font(23, bold=False)
    f_val = _load_font(21, bold=True)
    f_lbl = _load_font(21, bold=False)

    _draw_text_centered(d, W / 2, 42, "Paper 1 Factorial Campaign (N=30, 40 Days, 50 Matched Seeds per Cell)", f_title)

    # --- Panel A: Survival Rate ---
    ax1 = (140, 130, 1140, 860)
    d.rectangle(ax1, outline=(180, 180, 180), width=2)
    _draw_text_centered(d, (ax1[0] + ax1[2]) / 2, 102, "(A) Final Population Survival Rate (%)", f_sub)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = ax1[3] - (yv / 100.0) * (ax1[3] - ax1[1])
        d.line([(ax1[0], py), (ax1[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax1[0] - 58, py - 12), f"{yv}%", font=f_axis, fill=(60, 60, 60))

    n = len(rows)
    step_x = (ax1[2] - ax1[0]) / n
    colors = [(170, 170, 170), (140, 140, 140), (70, 130, 180), (50, 100, 155), (40, 155, 110), (30, 125, 90)]

    for i, r in enumerate(rows):
        cx = ax1[0] + (i + 0.5) * step_x
        mean_v = float(r["surv_mean"])
        sd_v = float(r["surv_sd"])
        bw = step_x * 0.52
        y_top = ax1[3] - (mean_v / 100.0) * (ax1[3] - ax1[1])
        d.rectangle([cx - bw / 2, y_top, cx + bw / 2, ax1[3]], fill=colors[i], outline=(30, 30, 30), width=2)

        # Error bar
        y_hi = ax1[3] - (min(100.0, mean_v + sd_v) / 100.0) * (ax1[3] - ax1[1])
        y_lo = ax1[3] - (max(0.0, mean_v - sd_v) / 100.0) * (ax1[3] - ax1[1])
        d.line([(cx, y_hi), (cx, y_lo)], fill=(20, 20, 20), width=3)
        d.line([(cx - 10, y_hi), (cx + 10, y_hi)], fill=(20, 20, 20), width=3)
        d.line([(cx - 10, y_lo), (cx + 10, y_lo)], fill=(20, 20, 20), width=3)

        _draw_text_centered(d, cx, max(ax1[1] + 18, y_hi - 20), f"{mean_v:.1f}%", f_val, fill=(20, 20, 20))
        _draw_text_centered(d, cx, ax1[3] + 62, SHORT_LABELS[r["treatment"]], f_lbl)

    # --- Panel B: Survivorship Bias (Gini_alive vs Gini_all) ---
    ax2 = (1300, 130, 2320, 860)
    d.rectangle(ax2, outline=(180, 180, 180), width=2)
    _draw_text_centered(d, (ax2[0] + ax2[2]) / 2, 102, "(B) Survivorship Bias: Gini (Alive) vs. Gini (All)", f_sub)

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = ax2[3] - yv * (ax2[3] - ax2[1])
        d.line([(ax2[0], py), (ax2[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax2[0] - 58, py - 12), f"{yv:.1f}", font=f_axis, fill=(60, 60, 60))

    step_x2 = (ax2[2] - ax2[0]) / n
    for i, r in enumerate(rows):
        cx = ax2[0] + (i + 0.5) * step_x2
        npos = int(r["n_pos_wealth"])
        bw = step_x2 * 0.34
        if npos < 5 or r["gini_alive_mean"] in ("", "N/A") or r["gini_all_mean"] in ("", "N/A"):
            # Low-n regimes (n=1,2): draw dashed placeholder instead of solid bars
            y_ph = ax2[3] - 0.10 * (ax2[3] - ax2[1])
            d.rectangle([cx - bw - 3, y_ph, cx + bw + 3, ax2[3]], fill=(245, 245, 245), outline=(160, 160, 160), width=2)
            _draw_text_centered(d, cx, y_ph - 26, f"N/A\n(n={npos})", f_lbl, fill=(110, 110, 110))
        else:
            g_al = float(r["gini_alive_mean"])
            g_all = float(r["gini_all_mean"])
            y_al = ax2[3] - g_al * (ax2[3] - ax2[1])
            y_all = ax2[3] - g_all * (ax2[3] - ax2[1])

            d.rectangle([cx - bw - 3, y_al, cx - 3, ax2[3]], fill=(90, 150, 210), outline=(30, 30, 30), width=2)
            d.rectangle([cx + 3, y_all, cx + bw + 3, ax2[3]], fill=(215, 95, 70), outline=(30, 30, 30), width=2)

            if g_all > 0.05:
                _draw_text_centered(d, cx - bw / 2 - 3, y_al - 16, f"{g_al:.2f}", f_lbl, fill=(30, 70, 120))
                _draw_text_centered(d, cx + bw / 2 + 3, y_all - 16, f"{g_all:.2f}", f_lbl, fill=(150, 40, 25))
        _draw_text_centered(d, cx, ax2[3] + 62, SHORT_LABELS[r["treatment"]], f_lbl)

    # Legend Panel B
    lx, ly = ax2[0] + 30, ax2[1] + 22
    d.rectangle([lx, ly, lx + 26, ly + 22], fill=(90, 150, 210), outline=(30, 30, 30), width=2)
    d.text((lx + 36, ly - 1), "Gini (Survivors only)", font=f_axis, fill=(30, 30, 30))
    d.rectangle([lx + 270, ly, lx + 296, ly + 22], fill=(215, 95, 70), outline=(30, 30, 30), width=2)
    d.text((lx + 306, ly - 1), "Gini (All initial agents, dead = 0)", font=f_axis, fill=(30, 30, 30))

    img.save(out_dir / "fig1_factorial_survival_gini.png", dpi=(300, 300))


def make_fig2(rows: List[Dict[str, str]], out_dir: Path) -> None:
    """Figure 2: (A) Monetary Acceptance (%) & HHI, (B) Unconditional Goods-to-Services Wealth Ratio."""
    W, H = 2400, 1080
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_title = _load_font(34, bold=True)
    f_sub = _load_font(28, bold=True)
    f_axis = _load_font(23, bold=False)
    f_val = _load_font(21, bold=True)
    f_lbl = _load_font(21, bold=False)

    _draw_text_centered(d, W / 2, 42, "Local Liquidity and Goods-Service Wealth Asymmetry", f_title)

    # --- Panel A: Non-Consumption Acceptance (%) and Payment Concentration HHI (x100 scale) ---
    ax1 = (140, 130, 1140, 860)
    d.rectangle(ax1, outline=(180, 180, 180), width=2)
    _draw_text_centered(d, (ax1[0] + ax1[2]) / 2, 102, "(A) Non-Consumption Acceptance (%) & Payment Concentration (HHI)", f_sub)

    for yv in [0, 10, 20, 30, 40, 50, 60]:
        py = ax1[3] - (yv / 60.0) * (ax1[3] - ax1[1])
        d.line([(ax1[0], py), (ax1[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax1[0] - 58, py - 12), f"{yv}%", font=f_axis, fill=(60, 60, 60))

    # Uniform HHI = 0.333 reference line (33.3%)
    py_uni = ax1[3] - (33.3 / 60.0) * (ax1[3] - ax1[1])
    for x0 in range(ax1[0], ax1[2], 18):
        d.line([(x0, py_uni), (min(ax1[2], x0 + 10), py_uni)], fill=(180, 50, 50), width=3)
    d.text((ax1[0] + 15, py_uni - 28), "Uniform 3-good HHI = 0.333", font=f_lbl, fill=(180, 50, 50))

    n = len(rows)
    step_x = (ax1[2] - ax1[0]) / n
    for i, r in enumerate(rows):
        cx = ax1[0] + (i + 0.5) * step_x
        acc = float(r["mon_accept_pct"])
        has_hhi = r["mon_hhi"] not in ("", "N/A")
        hhi = float(r["mon_hhi"]) * 100.0 if has_hhi else 0.0
        bw = step_x * 0.34

        y_acc = ax1[3] - (acc / 60.0) * (ax1[3] - ax1[1])
        d.rectangle([cx - bw - 3, y_acc, cx - 3, ax1[3]], fill=(45, 145, 115), outline=(30, 30, 30), width=2)
        if has_hhi:
            y_hhi = ax1[3] - (hhi / 60.0) * (ax1[3] - ax1[1])
            d.rectangle([cx + 3, y_hhi, cx + bw + 3, ax1[3]], fill=(225, 160, 50), outline=(30, 30, 30), width=2)
            _draw_text_centered(d, cx + bw / 2 + 3, y_hhi - 16, f"{hhi/100:.2f}", f_lbl, fill=(160, 100, 15))
        else:
            _draw_text_centered(d, cx + bw / 2 + 3, ax1[3] - 18, "N/A", f_lbl, fill=(120, 120, 120))

        if acc > 0.1:
            _draw_text_centered(d, cx - bw / 2 - 3, y_acc - 16, f"{acc:.1f}%", f_lbl, fill=(25, 95, 75))
        _draw_text_centered(d, cx, ax1[3] + 62, SHORT_LABELS[r["treatment"]], f_lbl)

    lx, ly = ax1[0] + 25, ax1[1] + 20
    d.rectangle([lx, ly, lx + 24, ly + 20], fill=(45, 145, 115), outline=(30, 30, 30), width=2)
    d.text((lx + 34, ly - 2), "Non-Consumption Acceptance (%)", font=f_axis, fill=(30, 30, 30))
    d.rectangle([lx + 405, ly, lx + 429, ly + 20], fill=(225, 160, 50), outline=(30, 30, 30), width=2)
    d.text((lx + 439, ly - 2), "Payment Concentration HHI (x100)", font=f_axis, fill=(30, 30, 30))

    # --- Panel B: Goods Wealth Share (F100..F111) ---
    resell_rows = [r for r in rows if int(r["resell"]) == 1]
    ax2 = (1300, 130, 2320, 860)
    d.rectangle(ax2, outline=(180, 180, 180), width=2)
    _draw_text_centered(d, (ax2[0] + ax2[2]) / 2, 102, "(B) Aggregate Goods Wealth Share S_G", f_sub)

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = ax2[3] - yv * (ax2[3] - ax2[1])
        d.line([(ax2[0], py), (ax2[2], py)], fill=(235, 235, 235), width=2)
        d.text((ax2[0] - 58, py - 12), f"{yv:.1f}", font=f_axis, fill=(60, 60, 60))

    # Per-capita parity line at S_G = 18 / (18 + 12) = 0.60
    py_par = ax2[3] - 0.60 * (ax2[3] - ax2[1])
    for x0 in range(ax2[0], ax2[2], 18):
        d.line([(x0, py_par), (min(ax2[2], x0 + 10), py_par)], fill=(60, 140, 60), width=3)

    step_x2 = (ax2[2] - ax2[0]) / len(resell_rows)
    bcolors = [(70, 130, 180), (50, 100, 155), (40, 155, 110), (215, 95, 70)]
    for i, r in enumerate(resell_rows):
        cx = ax2[0] + (i + 0.5) * step_x2
        val = float(r["agg_goods_share_mean"]) if r["agg_goods_share_mean"] not in ("", "N/A") else 0.0
        med_r = r["gs_ratio_median"]
        bw = step_x2 * 0.48
        y_top = ax2[3] - val * (ax2[3] - ax2[1])
        d.rectangle([cx - bw / 2, y_top, cx + bw / 2, ax2[3]], fill=bcolors[i], outline=(30, 30, 30), width=2)
        _draw_text_centered(d, cx, y_top - 28, f"{100*val:.1f}%\n(Med {med_r}x)", f_lbl, fill=(20, 20, 20))
        _draw_text_centered(d, cx, ax2[3] + 62, SHORT_LABELS[r["treatment"]], f_lbl)

    # Draw parity label on top of bars with a clean white pill so it is never occluded
    par_label = "Per-capita parity (0.60)"
    par_bbox = d.textbbox((ax2[0] + 14, py_par - 28), par_label, font=f_lbl)
    d.rectangle([par_bbox[0] - 4, par_bbox[1] - 2, par_bbox[2] + 4, par_bbox[3] + 2], fill=(255, 255, 255))
    d.text((ax2[0] + 14, py_par - 28), par_label, font=f_lbl, fill=(40, 120, 40))

    _draw_text_centered(d, ax2[0] + 3.0 * step_x2, ax2[1] + 28, "EOD Package: +9.2 pp S_G (p<0.001)", f_val, fill=(175, 45, 30))

    img.save(out_dir / "fig2_monetary_emergence_gs_ratio.png", dpi=(300, 300))


def main() -> None:
    study_dir = Path("outputs/paper1_study")
    fig_dir = study_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_summary(study_dir / "factorial_summary.csv")
    make_fig1(rows, fig_dir)
    make_fig2(rows, fig_dir)
    print(f"Generated Paper 1 figures in {fig_dir}")


if __name__ == "__main__":
    main()
