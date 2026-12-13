"""Campagna sperimentale multi-scala e multi-seed per pubblicazione scientifica (Journal ABM / Economia).

Esegue in parallelo 4 studi controllati:
  - Studio 1 (N=30, 20 seed, 40 gg): Frattura ontologica Beni vs Servizi & Moneta-Merce Endogena
  - Studio 2 (N=14, 20 seed, 35 gg): Collasso a cascata vs Riconversione produttiva (price-only vs anticipata)
  - Studio 3 (N=100, 20 seed, 40 gg): Ablazione istituzionale e comportamentale (Laissez-Faire, Altruismo,
                                       Ridistribuzione, Ribellione, Urgenza, Reputazione, Topologia, Learning)
  - Studio 4 (N=500 [5 seed] & N=1000 [10 seed], 20 gg): Verifica di scalabilita macro su reti sparse

Produce:
  - outputs/journal_study/all_runs_raw.csv
  - outputs/journal_study/study2_daily_curves.json
  - outputs/journal_study/summary_stats.csv
  - outputs/journal_study/paper_tables.md & paper_tables.tex
  - outputs/journal_study/figures/fig1..fig4 (.png 300 DPI, .svg vector, .pdf 300 DPI)
  - outputs/journal_study/matlab/plot_journal_results.m
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import html
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from sim_econ.config import SimulationConfig
from sim_econ.engine import SimulationEngine
from sim_econ.metrics import summarize_history
from sim_econ.models import AgentStrategy, ItemSpec, ItemType
from sim_econ.presets import build_parametric_scenario, preset_cascade_reconversion


# =====================================================================
# Statistiche pure Python/NumPy (Welch t-test & Mann-Whitney U)
# =====================================================================
def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def welch_t_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Test t di Welch approssimato normale a due code (accuratezza ottima per n>=15)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return 1.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se = math.sqrt(va / a.size + vb / b.size)
    if se <= 1e-12:
        return 1.0 if abs(float(np.mean(a) - np.mean(b))) <= 1e-12 else 0.0
    t_stat = abs(float(np.mean(a) - np.mean(b))) / se
    return float(min(1.0, max(0.0, 2.0 * (1.0 - _norm_cdf(t_stat)))))


def mann_whitney_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Test non parametrico U di Mann-Whitney a due code con correzione parimerito."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = a.size, b.size
    if n1 == 0 or n2 == 0:
        return 1.0
    combined = np.concatenate([a, b])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(n1 + n2, dtype=float)
    i = 0
    tie_corr = 0.0
    while i < sorted_vals.size:
        j = i + 1
        while j < sorted_vals.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t_cnt = j - i
        if t_cnt > 1:
            tie_corr += t_cnt ** 3 - t_cnt
        i = j
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    n_tot = n1 + n2
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_corr / max(1.0, n_tot * (n_tot - 1.0)))
    if var_u <= 1e-12:
        return 1.0
    z = abs(u1 - mu) / math.sqrt(var_u)
    return float(min(1.0, max(0.0, 2.0 * (1.0 - _norm_cdf(z)))))


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


# =====================================================================
# Costruttori scenari sperimentali
# =====================================================================
def _build_study1_config(treatment: str, seed: int) -> SimulationConfig:
    """Studio 1: Frattura ontologica Beni vs Servizi (N=30, 40 gg)."""
    items = [
        ItemSpec(0, "Cibo_3g", ItemType.GOOD, shelf_life_days=3.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(1, "Grano_15g", ItemType.GOOD, shelf_life_days=15.0, durability=1.0, base_value=1.5, essential=True),
        ItemSpec(2, "Metallo_Inf", ItemType.GOOD, shelf_life_days=math.inf, durability=1.0, base_value=2.0, essential=True),
        ItemSpec(3, "Trasporto_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
        ItemSpec(4, "Cura_Serv", ItemType.SERVICE, durability=0.0, base_value=1.0, essential=True),
    ]
    cfg = build_parametric_scenario(
        num_agents=30,
        num_goods=3,
        num_services=2,
        production_qty=10.0,
        requirement_qty=1.0,
        deprivation_hours_z=72.0,
        num_days=40,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=5,
        neighbors_contacted_per_hour=4,
        hoarder_share=0.20,
        intermediary_share=0.0,
        enable_reconversion=False,
        enable_learning=False,
        record_agent_item_tensors=False,
        seed=seed,
    )
    cfg.items = items
    if treatment == "S1_Baseline_NoMoney":
        cfg.enable_commodity_money = False
    elif treatment == "S1_EndogenousMoney":
        cfg.enable_commodity_money = True
    elif treatment == "S1_NoServiceDiscount":
        cfg.enable_commodity_money = True
        cfg.enable_service_eod_discount = False
    cfg.name = f"{treatment}_s{seed}"
    return cfg


def _build_study2_config(treatment: str, seed: int) -> SimulationConfig:
    """Studio 2: Collasso a cascata vs Riconversione produttiva (N=14, 35 gg)."""
    enable_rec = treatment != "S2_NoReconversion"
    cfg = preset_cascade_reconversion(num_days=35, enable_reconversion=enable_rec, seed=seed)
    cfg.network_param_k = 5
    cfg.neighbors_contacted_per_hour = 4
    cfg.enable_learning = False
    cfg.record_agent_item_tensors = False
    if treatment == "S2_Reconv_PriceOnly":
        cfg.reconversion_on_dying_producer = False
    elif treatment == "S2_Reconv_Anticipatory":
        cfg.reconversion_on_dying_producer = True
    cfg.name = f"{treatment}_s{seed}"
    return cfg


def _build_study3_or_4_config(treatment: str, n_agents: int, num_days: int, seed: int) -> SimulationConfig:
    """Studio 3 (N=100, 40 gg) & Studio 4 (N=500/1000, 20 gg)."""
    cfg = build_parametric_scenario(
        num_agents=n_agents,
        num_goods=3,
        num_services=2,
        production_qty=12.0,
        requirement_qty=1.0,
        deprivation_hours_z=72.0,
        num_days=num_days,
        central_market=False,
        network_topology="watts_strogatz",
        network_param_k=6 if n_agents <= 150 else 8,
        network_param_p=0.25,
        neighbors_contacted_per_hour=4,
        hoarder_share=0.25,
        intermediary_share=0.10,
        enable_reconversion=False,
        enable_learning=False,
        record_agent_item_tensors=False,
        seed=seed,
    )
    cfg.items[0].shelf_life_days = 3.0
    cfg.items[0].name = "Cibo_3g"
    cfg.items[1].shelf_life_days = 15.0
    cfg.items[1].name = "Grano_15g"
    cfg.items[2].shelf_life_days = math.inf
    cfg.items[2].name = "Sale_Inf"

    rng = np.random.default_rng(seed + 500)
    for ag in cfg.agents:
        ag.rebellion_propensity = float(np.round(rng.uniform(0.45, 0.95), 2))

    base_t = treatment.split("_", 2)[-1] if treatment.startswith("S4_") else treatment
    if "Altruism" in base_t:
        cfg.enable_altruism = True
        cfg.altruism_gift_fraction = 0.30
    if "Redist12" in base_t or "Redistribution" in base_t or "RedistPlusReb" in base_t:
        cfg.enable_wealth_redistribution = True
        cfg.redistribution_rate = 0.12
        cfg.redistribution_interval_days = 2
    if "25pct" in base_t:
        cfg.enable_wealth_redistribution = True
        cfg.redistribution_rate = 0.25
        cfg.redistribution_interval_days = 1
    if "Rebellion" in base_t or "RedistPlusReb" in base_t:
        cfg.enable_rebellion = True
        cfg.rebellion_stress_threshold = 0.40
        cfg.rebellion_seize_fraction = 0.40
    if "ConstantUrgency" in base_t:
        cfg.urgency_mode = "constant"
    if "NoReputation" in base_t:
        cfg.enable_reputation = False
    if "CentralMarket" in base_t:
        cfg.central_market = True
    if "ScaleFree_BA" in base_t:
        cfg.network_topology = "barabasi_albert"
    if "Learning_Evo" in base_t:
        cfg.enable_learning = True
        cfg.learning_mode = "evolutionary"
    if "Learning_RL" in base_t:
        cfg.enable_learning = True
        cfg.learning_mode = "rl"

    cfg.name = f"{treatment}_s{seed}"
    return cfg


def _worker_run(task: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    study_id, treatment, n_agents, num_days, seed = task
    if study_id == "Study1":
        cfg = _build_study1_config(treatment, seed)
    elif study_id == "Study2":
        cfg = _build_study2_config(treatment, seed)
    else:
        cfg = _build_study3_or_4_config(treatment, n_agents, num_days, seed)

    t0 = time.perf_counter()
    hist = SimulationEngine(cfg).run()
    elapsed = time.perf_counter() - t0
    sm = summarize_history(hist)

    # Ricchezza media finale separata per produttori di Beni vs Servizi (utile per Studio 1 & 3)
    final_w = hist.agent_wealth_value[-1]
    final_alive = hist.alive_mask[-1]
    final_prod = hist.agent_produced_item[-1]
    goods_w = [
        float(final_w[i])
        for i in range(len(cfg.agents))
        if final_alive[i] and final_prod[i] >= 0 and cfg.items[int(final_prod[i])].item_type == ItemType.GOOD
    ]
    serv_w = [
        float(final_w[i])
        for i in range(len(cfg.agents))
        if final_alive[i] and final_prod[i] >= 0 and cfg.items[int(final_prod[i])].item_type == ItemType.SERVICE
    ]

    indirect_pct = (100.0 * sm["indirect_resale_trades"] / max(1, sm["total_trades"]))
    # Campionamento curva di sopravvivenza giornaliera per figure media +- std
    h_day = cfg.hours_per_day
    daily_surv = (hist.alive_count[h_day - 1 :: h_day] / max(1, len(cfg.agents)) * 100.0).tolist()

    return {
        "study": study_id,
        "treatment": treatment,
        "n_agents": len(cfg.agents),
        "num_days": cfg.num_days,
        "seed": seed,
        "runtime_s": round(elapsed, 3),
        "survival_pct": round(sm["survival_rate"] * 100.0, 3),
        "total_trades": sm["total_trades"],
        "indirect_trades_pct": round(indirect_pct, 3),
        "final_gini": round(sm["final_gini_wealth"], 5),
        "mean_stress": round(sm["mean_stress"], 5),
        "total_rebellions": sm["total_rebellions"],
        "total_expropriated": round(sm["total_expropriated_units"], 3),
        "total_aid_gifts": sm["total_aid_gifts"],
        "total_redistributed": round(sm["total_redistributed_units"], 3),
        "total_reconversions": sm["total_reconversions"],
        "emergent_money": sm["emergent_commodity_money"] or "None",
        "money_score": round(sm["emergent_commodity_money_score"], 4),
        "mean_wealth_goods_prod": round(float(np.mean(goods_w)) if goods_w else 0.0, 3),
        "mean_wealth_service_prod": round(float(np.mean(serv_w)) if serv_w else 0.0, 3),
        "daily_surv_curve": daily_surv,
    }


class _DualCanvas:
    """Canvas ad alta risoluzione (300 DPI PNG + PDF + Vector SVG) senza dipendenze da Matplotlib."""

    def __init__(self, width: int, height: int, bg: Tuple[int, int, int] = (255, 255, 255)) -> None:
        from PIL import Image, ImageDraw, ImageFont

        self.w = width
        self.h = height
        self.img = Image.new("RGB", (width, height), bg)
        self.dr = ImageDraw.Draw(self.img)
        self.svg_parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="rgb({bg[0]},{bg[1]},{bg[2]})"/>',
        ]
        self._fonts: Dict[Tuple[int, bool], Any] = {}
        self._ImageFont = ImageFont

    def _font(self, size: int, bold: bool = False) -> Any:
        key = (size, bold)
        if key in self._fonts:
            return self._fonts[key]
        candidates = (
            [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf", "DejaVuSans-Bold.ttf"]
            if bold
            else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf", "DejaVuSans.ttf"]
        )
        fnt = None
        for cand in candidates:
            try:
                fnt = self._ImageFont.truetype(cand, size=size)
                break
            except Exception:
                continue
        if fnt is None:
            try:
                fnt = self._ImageFont.load_default(size=size)
            except Exception:
                fnt = self._ImageFont.load_default()
        self._fonts[key] = fnt
        return fnt

    @staticmethod
    def _rgb(c: Tuple[int, int, int]) -> str:
        return f"rgb({c[0]},{c[1]},{c[2]})"

    def rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill: Optional[Tuple[int, int, int]] = None,
        outline: Optional[Tuple[int, int, int]] = None,
        width: int = 1,
        rx: float = 0.0,
    ) -> None:
        if rx > 0 and hasattr(self.dr, "rounded_rectangle"):
            self.dr.rounded_rectangle([x0, y0, x1, y1], radius=rx, fill=fill, outline=outline, width=width)
        else:
            self.dr.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=width)
        fill_s = self._rgb(fill) if fill is not None else "none"
        str_s = self._rgb(outline) if outline is not None else "none"
        rx_s = f' rx="{rx:.1f}"' if rx > 0 else ""
        self.svg_parts.append(
            f'<rect x="{min(x0, x1):.1f}" y="{min(y0, y1):.1f}" width="{abs(x1 - x0):.1f}" '
            f'height="{abs(y1 - y0):.1f}"{rx_s} fill="{fill_s}" stroke="{str_s}" stroke-width="{width}"/>'
        )

    def line(
        self,
        pts: List[Tuple[float, float]],
        fill: Tuple[int, int, int],
        width: int = 2,
        dash: Optional[str] = None,
    ) -> None:
        self.dr.line(pts, fill=fill, width=width)
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_s = f' stroke-dasharray="{dash}"' if dash else ""
        self.svg_parts.append(
            f'<polyline fill="none" stroke="{self._rgb(fill)}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_s} points="{p_str}"/>'
        )

    def polygon(self, pts: List[Tuple[float, float]], fill: Tuple[int, int, int], opacity: float = 1.0) -> None:
        self.dr.polygon(pts, fill=fill)
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        op_s = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.svg_parts.append(f'<polygon points="{p_str}" fill="{self._rgb(fill)}"{op_s}/>')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: Tuple[int, int, int],
        outline: Optional[Tuple[int, int, int]] = None,
        width: int = 2,
    ) -> None:
        self.dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=width)
        str_s = self._rgb(outline) if outline is not None else "none"
        self.svg_parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{self._rgb(fill)}" '
            f'stroke="{str_s}" stroke-width="{width}"/>'
        )

    def arrow(self, x0: float, y0: float, x1: float, y1: float, fill: Tuple[int, int, int], width: int = 5) -> None:
        self.line([(x0, y0), (x1, y1)], fill=fill, width=width)
        ang = math.atan2(y1 - y0, x1 - x0)
        head = 16.0
        p1 = (x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
        p2 = (x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
        self.polygon([(x1, y1), p1, p2], fill=fill)

    def text(
        self,
        xy: Tuple[float, float],
        txt: str,
        fill: Tuple[int, int, int] = (25, 35, 50),
        size: int = 28,
        bold: bool = False,
        anchor: str = "la",
    ) -> None:
        self.dr.text(xy, txt, fill=fill, font=self._font(size, bold=bold), anchor=anchor)
        h_a, v_a = anchor[0], anchor[1]
        ta = {"l": "start", "m": "middle", "r": "end"}.get(h_a, "start")
        bl = {"a": "hanging", "m": "central", "d": "auto", "t": "hanging", "s": "auto"}.get(v_a, "hanging")
        wt = ' font-weight="bold"' if bold else ""
        self.svg_parts.append(
            f'<text x="{xy[0]:.1f}" y="{xy[1]:.1f}" fill="{self._rgb(fill)}" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="{size}"{wt} '
            f'text-anchor="{ta}" dominant-baseline="{bl}">{html.escape(txt)}</text>'
        )

    def save_bundle(self, base_no_ext: Path) -> List[Path]:
        png_p = base_no_ext.with_suffix(".png")
        pdf_p = base_no_ext.with_suffix(".pdf")
        svg_p = base_no_ext.with_suffix(".svg")
        self.img.save(png_p, format="PNG", dpi=(300, 300))
        self.img.save(pdf_p, format="PDF", resolution=300.0)
        svg_p.write_text("\n".join(self.svg_parts) + "\n</svg>\n", encoding="utf-8")
        return [png_p, svg_p, pdf_p]


def _draw_journal_figures(
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
    out_fig_dir: Path,
) -> List[Path]:
    """Genera 4 figure ad alta definizione (300 DPI PNG/PDF + SVG vettoriale) pronte per il paper."""
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []

    palette = [
        (31, 119, 180),   # Blue
        (44, 160, 44),    # Green
        (214, 39, 40),    # Red
        (255, 127, 14),   # Orange
        (148, 103, 189),  # Purple
        (23, 190, 207),   # Cyan
        (140, 86, 75),    # Brown
        (227, 119, 194),  # Pink
        (127, 127, 127),  # Gray
        (188, 189, 34),   # Olive
        (23, 86, 155),    # Navy
        (180, 75, 35),    # Rust
    ]

    # =========================================================================
    # FIGURE 1: Model Architecture + Study 1 (Goods vs. Services & Money)
    # =========================================================================
    c1 = _DualCanvas(3000, 1380, bg=(252, 253, 255))
    c1.text((1500, 32), "Figure 1. Model Cycle & Goods-Services Structural Asymmetry (Study 1, N=30, 20 Seeds)",
            fill=(15, 25, 40), size=44, bold=True, anchor="ma")

    # Panel 1A: Daily Agent Loop Diagram
    c1.text((510, 115), "A. Daily Agent Simulation Cycle (24h Loop)", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    c1.rect(60, 165, 960, 1280, fill=(246, 249, 253), outline=(190, 205, 225), width=3, rx=18)
    blocks = [
        ("1. Production & Stocks", "Goods: FIFO batches (shelf life 1..inf d)", "Services: non-storable daily capacity (reset 00:00)", (225, 238, 252), (45, 105, 180)),
        ("2. Network Search & Barter", "k local neighbors + referrals; variable barter ratios", "Hyperbolic urgency x(t) & endogenous commodity money", (226, 246, 232), (44, 150, 75)),
        ("3. EOD Decay & Institutions", "FIFO spoilage + service EOD discount", "Altruism, fiscal redistribution & stress-triggered rebellion", (255, 240, 224), (215, 110, 20)),
        ("4. Adaptation & Mortality", "Survival check against deprivation window z", "Fragility-aware reconversion & Evo/RL updates", (245, 232, 248), (135, 75, 165)),
    ]
    by = 205
    for idx, (ttl, l1, l2, bgc, bdc) in enumerate(blocks):
        c1.rect(105, by, 915, by + 205, fill=bgc, outline=bdc, width=4, rx=16)
        c1.text((510, by + 28), ttl, fill=(20, 30, 50), size=29, bold=True, anchor="ma")
        c1.text((510, by + 88), l1, fill=(40, 50, 65), size=23, anchor="ma")
        c1.text((510, by + 135), l2, fill=(40, 50, 65), size=23, anchor="ma")
        if idx < 3:
            c1.arrow(510, by + 208, 510, by + 258, fill=(85, 100, 125), width=5)
        by += 268

    s1_defs = [
        ("S1_Baseline_NoMoney", "Baratto / No Money", "No Money"),
        ("S1_EndogenousMoney", "Endog. Money", "Endog. Money"),
        ("S1_NoServiceDiscount", "No Serv. Disc.", "No Serv. Disc."),
    ]

    # Panel 1B: Study 1 Survival vs Indirect Resales (%)
    c1.text((1530, 108), "B. Survival Rate vs. Indirect Commodity Exchanges", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    c1.rect(1125, 152, 1935, 198, fill=(248, 250, 253), outline=(205, 214, 228), width=2, rx=8)
    c1.rect(1145, 163, 1175, 187, fill=palette[0])
    c1.text((1188, 175), "Survival Rate (%)", fill=(25, 35, 50), size=23, bold=True, anchor="lm")
    c1.rect(1440, 163, 1470, 187, fill=palette[3])
    c1.text((1483, 175), "Indirect Commodity Resales (%)", fill=(25, 35, 50), size=23, bold=True, anchor="lm")
    p1x0, p1y0, p1x1, p1y1 = 1110, 215, 1950, 1160
    c1.rect(p1x0, p1y0, p1x1, p1y1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = p1y1 - frac * (p1y1 - p1y0)
        c1.line([(p1x0, yy), (p1x1, yy)], fill=(232, 237, 245), width=2)
        c1.text((p1x0 - 15, yy), f"{frac * 100:.0f}%", fill=(55, 65, 80), size=24, anchor="rm")
    slot1 = (p1x1 - p1x0) / 3.0
    for i, (tr, _, short_lbl) in enumerate(s1_defs):
        runs = grouped.get(("Study1", tr), [])
        if not runs:
            continue
        surv_vals = np.array([r["survival_pct"] for r in runs], dtype=float)
        ind_vals = np.array([r["indirect_trades_pct"] for r in runs], dtype=float)
        m_s, sd_s = float(np.mean(surv_vals)), float(np.std(surv_vals, ddof=1))
        m_i, sd_i = float(np.mean(ind_vals)), float(np.std(ind_vals, ddof=1))
        gx = p1x0 + i * slot1
        bw = slot1 * 0.34
        # Bar 1: Survival
        x_s = gx + slot1 * 0.14
        y_s = p1y1 - (m_s / 100.0) * (p1y1 - p1y0)
        c1.rect(x_s, y_s, x_s + bw, p1y1, fill=palette[0])
        yh = p1y1 - min(100.0, m_s + sd_s) / 100.0 * (p1y1 - p1y0)
        yl = p1y1 - max(0.0, m_s - sd_s) / 100.0 * (p1y1 - p1y0)
        cx_s = x_s + bw / 2
        c1.line([(cx_s, yh), (cx_s, yl)], fill=(20, 20, 20), width=4)
        c1.line([(cx_s - 10, yh), (cx_s + 10, yh)], fill=(20, 20, 20), width=3)
        c1.line([(cx_s - 10, yl), (cx_s + 10, yl)], fill=(20, 20, 20), width=3)
        c1.text((cx_s, yh - 30), f"{m_s:.1f}%", fill=(15, 30, 50), size=23, bold=True, anchor="ma")
        # Bar 2: Indirect %
        x_i = x_s + bw + 14
        y_i = p1y1 - (m_i / 100.0) * (p1y1 - p1y0)
        c1.rect(x_i, y_i, x_i + bw, p1y1, fill=palette[3])
        yhi = p1y1 - min(100.0, m_i + sd_i) / 100.0 * (p1y1 - p1y0)
        yli = p1y1 - max(0.0, m_i - sd_i) / 100.0 * (p1y1 - p1y0)
        cx_i = x_i + bw / 2
        c1.line([(cx_i, yhi), (cx_i, yli)], fill=(20, 20, 20), width=4)
        c1.line([(cx_i - 10, yhi), (cx_i + 10, yhi)], fill=(20, 20, 20), width=3)
        c1.line([(cx_i - 10, yli), (cx_i + 10, yli)], fill=(20, 20, 20), width=3)
        c1.text((cx_i, yhi - 30), f"{m_i:.1f}%", fill=(130, 60, 0), size=23, bold=True, anchor="ma")
        c1.text((gx + slot1 / 2, p1y1 + 25), short_lbl, fill=(25, 35, 50), size=25, bold=True, anchor="ma")

    # Panel 1C: Wealth Gap Goods vs Service Producers
    c1.text((2525, 108), "C. Final Wealth: Goods vs. Service Producers", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    c1.rect(2125, 152, 2930, 198, fill=(248, 250, 253), outline=(205, 214, 228), width=2, rx=8)
    c1.rect(2145, 163, 2175, 187, fill=(22, 145, 130))
    c1.text((2188, 175), "Goods Producers", fill=(25, 35, 50), size=23, bold=True, anchor="lm")
    c1.rect(2490, 163, 2520, 187, fill=palette[2])
    c1.text((2533, 175), "Service Producers", fill=(25, 35, 50), size=23, bold=True, anchor="lm")
    p2x0, p2y0, p2x1, p2y1 = 2110, 215, 2940, 1160
    c1.rect(p2x0, p2y0, p2x1, p2y1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    max_w_val = 240.0
    for tick in (0, 60, 120, 180, 240):
        yy = p2y1 - (tick / max_w_val) * (p2y1 - p2y0)
        c1.line([(p2x0, yy), (p2x1, yy)], fill=(232, 237, 245), width=2)
        c1.text((p2x0 - 15, yy), f"{tick}", fill=(55, 65, 80), size=24, anchor="rm")
    slot2 = (p2x1 - p2x0) / 3.0
    for i, (tr, _, short_lbl) in enumerate(s1_defs):
        runs = grouped.get(("Study1", tr), [])
        if not runs:
            continue
        mg = float(np.mean([r["mean_wealth_goods_prod"] for r in runs]))
        ms = float(np.mean([r["mean_wealth_service_prod"] for r in runs]))
        gx = p2x0 + i * slot2
        bw = slot2 * 0.34
        xg = gx + slot2 * 0.14
        yg = p2y1 - (mg / max_w_val) * (p2y1 - p2y0)
        c1.rect(xg, yg, xg + bw, p2y1, fill=(22, 145, 130))
        c1.text((xg + bw / 2, yg - 30), f"{mg:.1f}", fill=(12, 90, 80), size=23, bold=True, anchor="ma")
        xs = xg + bw + 14
        ys = p2y1 - (ms / max_w_val) * (p2y1 - p2y0)
        c1.rect(xs, ys, xs + bw, p2y1, fill=palette[2])
        c1.text((xs + bw / 2, ys - 30), f"{ms:.1f}", fill=(150, 25, 25), size=23, bold=True, anchor="ma")
        c1.text((gx + slot2 / 2, p2y1 + 25), short_lbl, fill=(25, 35, 50), size=25, bold=True, anchor="ma")

    files.extend(c1.save_bundle(out_fig_dir / "fig1_model_and_study1_goods_services"))

    # =========================================================================
    # FIGURE 2: Study 2 - Cascade Collapse vs Reconversion (300 DPI + SVG)
    # =========================================================================
    s2_keys = [
        ("Study2", "S2_NoReconversion", "No Reconversion (Collapse, 0.0%)", palette[2]),
        ("Study2", "S2_Reconv_PriceOnly", "Reconversion: Price-Only (9.3%, p=0.004)", palette[0]),
        ("Study2", "S2_Reconv_Anticipatory", "Reconversion: Anticipatory (6.8%, p=0.019)", palette[1]),
    ]
    has_s2_curves = any(
        grouped.get((st_id, tr)) and "daily_surv_curve" in grouped[(st_id, tr)][0]
        for st_id, tr, _, _ in s2_keys
    )
    if has_s2_curves:
        c2 = _DualCanvas(3000, 1350, bg=(252, 253, 255))
        c2.text((1500, 32), "Figure 2. Cascade Supply-Chain Collapse vs. Productive Reconversion (Study 2, N=14, 20 Seeds)",
                fill=(15, 25, 40), size=44, bold=True, anchor="ma")
        px0, py0, px1, py1 = 270, 150, 2160, 1170
        c2.rect(px0, py0, px1, py1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = py1 - frac * (py1 - py0)
            c2.line([(px0, yy), (px1, yy)], fill=(232, 237, 245), width=2)
            c2.text((px0 - 18, yy), f"{frac * 100:.0f}%", fill=(55, 65, 80), size=26, anchor="rm")
        for day_t in (0, 5, 10, 15, 20, 25, 30, 35):
            xx = px0 + (day_t / 35.0) * (px1 - px0)
            c2.line([(xx, py0), (xx, py1)], fill=(242, 245, 250), width=2)
            c2.text((xx, py1 + 22), f"{day_t}", fill=(55, 65, 80), size=25, anchor="ma")
        c2.text(((px0 + px1) / 2, py1 + 78), "Simulation Days (Cascade Failure Shock Window)",
                fill=(25, 35, 50), size=30, bold=True, anchor="ma")
        c2.text((92, (py0 + py1) / 2 - 18), "Survival", fill=(25, 35, 50), size=28, bold=True, anchor="mm")
        c2.text((92, (py0 + py1) / 2 + 18), "(%)", fill=(25, 35, 50), size=26, bold=True, anchor="mm")

        # Draw shaded bands first, then solid mean lines on top
        for st_id, tr, _, col in s2_keys:
            runs = grouped.get((st_id, tr), [])
            if not runs:
                continue
            mat = np.array([r["daily_surv_curve"] for r in runs], dtype=float)
            mean_c = np.mean(mat, axis=0)
            std_c = np.std(mat, axis=0)
            n_d = mean_c.size
            poly_top = [(px0 + (d / max(1, n_d - 1)) * (px1 - px0), py1 - min(100.0, mean_c[d] + std_c[d]) / 100.0 * (py1 - py0)) for d in range(n_d)]
            poly_bot = [(px0 + (d / max(1, n_d - 1)) * (px1 - px0), py1 - max(0.0, mean_c[d] - std_c[d]) / 100.0 * (py1 - py0)) for d in range(n_d - 1, -1, -1)]
            tint = (int(col[0] * 0.22 + 255 * 0.78), int(col[1] * 0.22 + 255 * 0.78), int(col[2] * 0.22 + 255 * 0.78))
            c2.polygon(poly_top + poly_bot, fill=tint, opacity=0.45)

        c2.rect(2195, py0, 2945, py0 + 340, fill=(250, 252, 255), outline=(190, 205, 225), width=3, rx=12)
        c2.text((2225, py0 + 25), "Treatment (Mean ± 1 SD)", fill=(20, 30, 50), size=28, bold=True, anchor="la")
        for idx, (st_id, tr, lbl, col) in enumerate(s2_keys):
            runs = grouped.get((st_id, tr), [])
            if not runs:
                continue
            mat = np.array([r["daily_surv_curve"] for r in runs], dtype=float)
            mean_c = np.mean(mat, axis=0)
            n_d = mean_c.size
            pts = [(px0 + (d / max(1, n_d - 1)) * (px1 - px0), py1 - mean_c[d] / 100.0 * (py1 - py0)) for d in range(n_d)]
            c2.line(pts, fill=col, width=7)
            ly = py0 + 95 + idx * 70
            c2.line([(2225, ly), (2295, ly)], fill=col, width=7)
            c2.text((2310, ly), lbl, fill=(25, 35, 50), size=25, anchor="lm")

        files.extend(c2.save_bundle(out_fig_dir / "fig2_study2_cascade_vs_reconversion"))

    # =========================================================================
    # FIGURE 3: Study 3 - Institutional Ablation & Inequality-Conflict Trade-off
    # =========================================================================
    s3_order = [
        ("S3_2_Altruism", "Altruism (30% gift)"),
        ("S3_9_CentralMarket", "Central Market"),
        ("S3_6_Redist12_Plus_Rebellion", "Redist. 12% + Rebellion"),
        ("S3_5_Rebellion_Only", "Rebellion Only"),
        ("S3_4_Redistribution_25pct", "Redistribution (25%)"),
        ("S3_3_Redistribution_12pct", "Redistribution (12%)"),
        ("S3_7_ConstantUrgency", "Constant Urgency"),
        ("S3_8_NoReputation", "No Reputation"),
        ("S3_1_LaissezFaire", "Laissez-Faire (Base)"),
        ("S3_11_Learning_Evo", "Evolutionary Learning"),
        ("S3_12_Learning_RL", "RL Learning"),
        ("S3_10_ScaleFree_BA", "Scale-Free (BA)"),
    ]
    c3 = _DualCanvas(3000, 1450, bg=(252, 253, 255))
    c3.text((1500, 32), "Figure 3. Institutional Ablation & Equity-Conflict Trade-off (Study 3, N=100, 40 Days, 20 Seeds)",
            fill=(15, 25, 40), size=44, bold=True, anchor="ma")

    # Panel 3A: Horizontal Bar Chart of Survival % (Mean +- SD)
    c3.text((1040, 112), "A. Final Survival Rate Across Regimes (Mean ± 1 SD)", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    bx0, by0, bx1, by1 = 430, 165, 1680, 1280
    c3.rect(bx0, by0, bx1, by1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = bx0 + frac * (bx1 - bx0)
        c3.line([(xx, by0), (xx, by1)], fill=(232, 237, 245), width=2)
        c3.text((xx, by1 + 22), f"{frac * 100:.0f}%", fill=(55, 65, 80), size=24, anchor="ma")
    c3.text(((bx0 + bx1) / 2, by1 + 75), "Survival Rate (%)", fill=(25, 35, 50), size=28, bold=True, anchor="ma")

    slot_h = (by1 - by0) / len(s3_order)
    for i, (tr, short) in enumerate(s3_order):
        runs = grouped.get(("Study3", tr), [])
        if not runs:
            continue
        vals = np.array([r["survival_pct"] for r in runs], dtype=float)
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        cy = by0 + (i + 0.5) * slot_h
        bh = slot_h * 0.58
        x_end = bx0 + (m / 100.0) * (bx1 - bx0)
        col = (60, 145, 75) if m >= 80.0 else ((185, 70, 60) if m < 62.0 else (45, 115, 175))
        if tr == "S3_1_LaissezFaire":
            col = (95, 105, 120)
        c3.rect(bx0, cy - bh / 2, x_end, cy + bh / 2, fill=col)
        x_hi = bx0 + min(100.0, m + sd) / 100.0 * (bx1 - bx0)
        x_lo = bx0 + max(0.0, m - sd) / 100.0 * (bx1 - bx0)
        c3.line([(x_lo, cy), (x_hi, cy)], fill=(20, 20, 20), width=4)
        c3.line([(x_lo, cy - 10), (x_lo, cy + 10)], fill=(20, 20, 20), width=3)
        c3.line([(x_hi, cy - 10), (x_hi, cy + 10)], fill=(20, 20, 20), width=3)
        c3.text((bx0 - 16, cy), short, fill=(25, 35, 50), size=24, bold=(tr == "S3_1_LaissezFaire"), anchor="rm")
        c3.text((x_hi + 14, cy), f"{m:.1f}±{sd:.1f}%", fill=(20, 30, 45), size=22, bold=True, anchor="lm")

    # Panel 3B: Gini vs Survival Trade-off Scatter
    c3.text((2385, 112), "B. Equity-Survival-Conflict Trade-off (Gini vs. Survival)", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    sx0, sy0, sx1, sy1 = 1860, 165, 2930, 1280
    c3.rect(sx0, sy0, sx1, sy1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    for g_tk in (0.0, 0.2, 0.4, 0.6, 0.8):
        xx = sx0 + (g_tk / 0.9) * (sx1 - sx0)
        c3.line([(xx, sy0), (xx, sy1)], fill=(235, 240, 246), width=2)
        c3.text((xx, sy1 + 22), f"{g_tk:.1f}", fill=(55, 65, 80), size=24, anchor="ma")
    for s_tk in (50, 60, 70, 80, 90, 100):
        yy = sy1 - ((s_tk - 50.0) / 50.0) * (sy1 - sy0)
        c3.line([(sx0, yy), (sx1, yy)], fill=(235, 240, 246), width=2)
        c3.text((sx0 - 15, yy), f"{s_tk}%", fill=(55, 65, 80), size=24, anchor="rm")
    c3.text(((sx0 + sx1) / 2, sy1 + 75), "Wealth Gini Coefficient (Lower = More Equal)", fill=(25, 35, 50), size=28, bold=True, anchor="ma")

    scatter_specs = [
        ("S3_4_Redistribution_25pct", "Redist. 25%", (25, 145, 95), (-10, -58), "ma"),
        ("S3_3_Redistribution_12pct", "Redist. 12%", (44, 160, 44), (-16, 46), "ma"),
        ("S3_6_Redist12_Plus_Rebellion", "Redist12+Reb (149 reb.)", (148, 103, 189), (30, -48), "la"),
        ("S3_5_Rebellion_Only", "Rebellion (229 reb.)", (214, 39, 40), (26, 22), "la"),
        ("S3_9_CentralMarket", "Central Market", (23, 155, 180), (-22, -38), "ra"),
        ("S3_2_Altruism", "Altruism (866 aid)", (255, 127, 14), (-22, -34), "ra"),
        ("S3_1_LaissezFaire", "Laissez-Faire", (85, 95, 110), (-22, 24), "ra"),
        ("S3_10_ScaleFree_BA", "Scale-Free BA", (140, 86, 75), (-22, 26), "ra"),
        ("S3_12_Learning_RL", "Learning RL", (180, 75, 35), (-22, -26), "ra"),
    ]
    for tr, lbl, col, (dx, dy), anc in scatter_specs:
        runs = grouped.get(("Study3", tr), [])
        if not runs:
            continue
        gm = float(np.mean([r["final_gini"] for r in runs]))
        sm_v = float(np.mean([r["survival_pct"] for r in runs]))
        reb_m = float(np.mean([r["total_rebellions"] for r in runs]))
        cx = sx0 + (gm / 0.9) * (sx1 - sx0)
        cy = sy1 - ((sm_v - 50.0) / 50.0) * (sy1 - sy0)
        rad = 18 if reb_m < 1 else 24
        c3.circle(cx, cy, rad, fill=col, outline=(25, 25, 25), width=3)
        c3.line([(cx, cy), (cx + dx * 0.75, cy + dy * 0.75)], fill=(120, 130, 145), width=2)
        c3.text((cx + dx, cy + dy), lbl, fill=(20, 30, 45), size=23, bold=True, anchor=anc)

    files.extend(c3.save_bundle(out_fig_dir / "fig3_study3_institutional_ablation"))

    # =========================================================================
    # FIGURE 4: Study 4 - Scalability N=100 vs N=500 vs N=1000
    # =========================================================================
    regimes = ["LaissezFaire", "Altruism", "Redistribution", "Rebellion", "RedistPlusReb"]
    reg_labels = ["Laissez-Faire", "Altruism", "Redistribution", "Rebellion", "Redist+Reb"]
    s3_exact = ["S3_1_LaissezFaire", "S3_2_Altruism", "S3_3_Redistribution_12pct", "S3_5_Rebellion_Only", "S3_6_Redist12_Plus_Rebellion"]
    scale_defs = [
        (f"N=100 ({len(grouped.get(('Study3', s3_exact[0]), []))} seeds)", "Study3", s3_exact, palette[0]),
        (f"N=500 ({len(grouped.get(('Study4_500', 'S4_500_LaissezFaire'), []))} seeds)", "Study4_500", [f"S4_500_{r}" for r in regimes], palette[1]),
        (f"N=1000 ({len(grouped.get(('Study4_1000', 'S4_1000_LaissezFaire'), []))} seeds)", "Study4_1000", [f"S4_1000_{r}" for r in regimes], palette[3]),
    ]

    c4 = _DualCanvas(3000, 1380, bg=(252, 253, 255))
    c4.text((1500, 32), "Figure 4. Macro-Scale Robustness Across N=100, N=500, and N=1000 Agents (Study 4)",
            fill=(15, 25, 40), size=44, bold=True, anchor="ma")

    # Legend top-center under title
    lx = 980
    for s_lbl, _, _, col in scale_defs:
        c4.rect(lx, 102, lx + 34, 130, fill=col)
        c4.text((lx + 46, 116), s_lbl, fill=(25, 35, 50), size=26, bold=True, anchor="lm")
        lx += 370

    # Panel 4A: Survival % across scales
    c4.text((810, 165), "A. Survival Rate % (Mean ± 1 SD)", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    ax0, ay0, ax1, ay1 = 150, 215, 1460, 1210
    c4.rect(ax0, ay0, ax1, ay1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = ay1 - frac * (ay1 - ay0)
        c4.line([(ax0, yy), (ax1, yy)], fill=(232, 237, 245), width=2)
        c4.text((ax0 - 15, yy), f"{frac * 100:.0f}%", fill=(55, 65, 80), size=24, anchor="rm")
    grp_w = (ax1 - ax0) / len(regimes)
    for r_i, r_lbl in enumerate(reg_labels):
        gx = ax0 + r_i * grp_w
        c4.text((gx + grp_w / 2, ay1 + 25), r_lbl, fill=(25, 35, 50), size=24, bold=True, anchor="ma")
        bw = (grp_w * 0.78) / 3.0
        for s_i, (_, st_id, tr_list, col) in enumerate(scale_defs):
            runs = grouped.get((st_id, tr_list[r_i]), [])
            if not runs:
                continue
            vals = np.array([r["survival_pct"] for r in runs], dtype=float)
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            x_l = gx + grp_w * 0.11 + s_i * bw
            y_t = ay1 - (m / 100.0) * (ay1 - ay0)
            c4.rect(x_l, y_t, x_l + bw - 6, ay1, fill=col)
            cx = x_l + (bw - 6) / 2
            yh = ay1 - min(100.0, m + sd) / 100.0 * (ay1 - ay0)
            yl = ay1 - max(0.0, m - sd) / 100.0 * (ay1 - ay0)
            c4.line([(cx, yh), (cx, yl)], fill=(20, 20, 20), width=3)
            c4.line([(cx - 7, yh), (cx + 7, yh)], fill=(20, 20, 20), width=2)
            c4.line([(cx - 7, yl), (cx + 7, yl)], fill=(20, 20, 20), width=2)
            c4.text((cx, yh - 28), f"{m:.0f}", fill=(20, 30, 45), size=21, bold=True, anchor="ma")

    # Panel 4B: Wealth Gini across scales
    c4.text((2260, 165), "B. Final Wealth Inequality (Gini ± 1 SD)", fill=(25, 40, 65), size=32, bold=True, anchor="ma")
    gx0, gy0, gx1, gy1 = 1600, 215, 2910, 1210
    c4.rect(gx0, gy0, gx1, gy1, fill=(255, 255, 255), outline=(165, 175, 190), width=3)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = gy1 - frac * (gy1 - gy0)
        c4.line([(gx0, yy), (gx1, yy)], fill=(232, 237, 245), width=2)
        c4.text((gx0 - 15, yy), f"{frac:.2f}", fill=(55, 65, 80), size=24, anchor="rm")
    grp_w2 = (gx1 - gx0) / len(regimes)
    for r_i, r_lbl in enumerate(reg_labels):
        gx = gx0 + r_i * grp_w2
        c4.text((gx + grp_w2 / 2, gy1 + 25), r_lbl, fill=(25, 35, 50), size=24, bold=True, anchor="ma")
        bw = (grp_w2 * 0.78) / 3.0
        for s_i, (_, st_id, tr_list, col) in enumerate(scale_defs):
            runs = grouped.get((st_id, tr_list[r_i]), [])
            if not runs:
                continue
            vals = np.array([r["final_gini"] for r in runs], dtype=float)
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            x_l = gx + grp_w2 * 0.11 + s_i * bw
            y_t = gy1 - m * (gy1 - gy0)
            c4.rect(x_l, y_t, x_l + bw - 6, gy1, fill=col)
            cx = x_l + (bw - 6) / 2
            yh = gy1 - min(1.0, m + sd) * (gy1 - gy0)
            yl = gy1 - max(0.0, m - sd) * (gy1 - gy0)
            c4.line([(cx, yh), (cx, yl)], fill=(20, 20, 20), width=3)
            c4.line([(cx - 7, yh), (cx + 7, yh)], fill=(20, 20, 20), width=2)
            c4.line([(cx - 7, yl), (cx + 7, yl)], fill=(20, 20, 20), width=2)
            c4.text((cx, yh - 28), f"{m:.2f}", fill=(20, 30, 45), size=20, bold=True, anchor="ma")

    files.extend(c4.save_bundle(out_fig_dir / "fig4_study4_scalability"))
    return files


def _build_all_tasks() -> List[Tuple[str, str, int, int, int]]:
    tasks: List[Tuple[str, str, int, int, int]] = []

    # Studio 1: N=30, 20 seed, 40 gg
    for tr in ("S1_Baseline_NoMoney", "S1_EndogenousMoney", "S1_NoServiceDiscount"):
        for s in range(1, 21):
            tasks.append(("Study1", tr, 30, 40, 100 + s))

    # Studio 2: N=14, 20 seed, 35 gg
    for tr in ("S2_NoReconversion", "S2_Reconv_PriceOnly", "S2_Reconv_Anticipatory"):
        for s in range(1, 21):
            tasks.append(("Study2", tr, 14, 35, 200 + s))

    # Studio 3: N=100, 20 seed, 40 gg (12 trattamenti)
    s3_treatments = [
        "S3_1_LaissezFaire",
        "S3_2_Altruism",
        "S3_3_Redistribution_12pct",
        "S3_4_Redistribution_25pct",
        "S3_5_Rebellion_Only",
        "S3_6_Redist12_Plus_Rebellion",
        "S3_7_ConstantUrgency",
        "S3_8_NoReputation",
        "S3_9_CentralMarket",
        "S3_10_ScaleFree_BA",
        "S3_11_Learning_Evo",
        "S3_12_Learning_RL",
    ]
    for tr in s3_treatments:
        for s in range(1, 21):
            tasks.append(("Study3", tr, 100, 40, 300 + s))

    # Studio 4: Scalabilita N=500 (5 seed, 20 gg) e N=1000 (10 seed, 20 gg)
    for reg in ("LaissezFaire", "Altruism", "Redistribution", "Rebellion", "RedistPlusReb"):
        for s in range(1, 6):
            tasks.append(("Study4_500", f"S4_500_{reg}", 500, 20, 500 + s))
        for s in range(1, 11):
            tasks.append(("Study4_1000", f"S4_1000_{reg}", 1000, 20, 1000 + s))

    return tasks


def _save_raw_and_curves(results: List[Dict[str, Any]], out_root: Path) -> None:
    results.sort(key=lambda r: (r["study"], r["treatment"], r["seed"]))
    raw_fields = [k for k in results[0].keys() if k != "daily_surv_curve"]
    raw_csv = out_root / "all_runs_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in raw_fields})

    s2_curves = {
        f"{r['treatment']}|{r['seed']}": r["daily_surv_curve"]
        for r in results
        if r["study"] == "Study2" and "daily_surv_curve" in r
    }
    if s2_curves:
        (out_root / "study2_daily_curves.json").write_text(json.dumps(s2_curves), encoding="utf-8")


def run_all_journal_studies(out_root: Path = Path("outputs/journal_study"), append_missing: bool = False) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    all_tasks = _build_all_tasks()

    results: List[Dict[str, Any]] = []
    curves_path = out_root / "study2_daily_curves.json"
    saved_curves: Dict[str, List[float]] = {}
    if curves_path.exists():
        saved_curves = json.loads(curves_path.read_text(encoding="utf-8"))

    existing_keys = set()
    raw_csv = out_root / "all_runs_raw.csv"
    if append_missing and raw_csv.exists():
        results = _load_raw_csv(out_root)
        for r in results:
            key = (r["study"], r["treatment"], int(r["n_agents"]), int(r["num_days"]), int(r["seed"]))
            c_key = f"{r['treatment']}|{r['seed']}"
            if r["study"] == "Study2" and c_key in saved_curves:
                r["daily_surv_curve"] = saved_curves[c_key]
            # Forza ri-esecuzione rapida di Study2 solo se mancano le curve giornaliere
            if r["study"] == "Study2" and "daily_surv_curve" not in r:
                continue
            existing_keys.add(key)

    tasks = [t for t in all_tasks if t not in existing_keys]
    if existing_keys:
        # Rimuovi righe eventualmente incomplete che stiamo per ri-eseguire
        rerun_ids = {(t[0], t[1], t[4]) for t in tasks}
        results = [r for r in results if (r["study"], r["treatment"], int(r["seed"])) not in rerun_ids]

    max_w = min(24, os.cpu_count() or 4)
    if tasks:
        print(f"Avvio campagna scientifica: {len(tasks)} simulazioni su {max_w} worker (gia presenti: {len(results)})...")
        t_start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            futures = [pool.submit(_worker_run, t) for t in tasks]
            done = 0
            for fut in as_completed(futures):
                results.append(fut.result())
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"  Completate {done}/{len(tasks)} ({time.perf_counter() - t_start:.1f}s)")
    else:
        print(f"Tutte le {len(results)} simulazioni sono gia presenti.")

    _save_raw_and_curves(results, out_root)
    _aggregate_and_export(results, out_root)


def _aggregate_and_export(results: List[Dict[str, Any]], out_root: Path) -> None:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in results:
        grouped.setdefault((r["study"], r["treatment"]), []).append(r)

    baselines = {
        "Study1": "S1_Baseline_NoMoney",
        "Study2": "S2_NoReconversion",
        "Study3": "S3_1_LaissezFaire",
        "Study4_500": "S4_500_LaissezFaire",
        "Study4_1000": "S4_1000_LaissezFaire",
    }

    summary_rows: List[Dict[str, Any]] = []
    md_lines = [
        "# Risultati Campagna Sperimentale Multi-Scala\n",
        "| Studio | Trattamento | N | Seed | Sopravv. % (Media ± SD) | Scambi (Media) | Gini (Media ± SD) | Stress | Ribell. | Aiuti | Ridist. | p (MWU vs Base) | Moneta-Merce |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation and Scalability Results Across Institutional and Behavioral Regimes}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Study & Treatment & $N$ & Seeds & Survival (\%) & Trades & Gini & Rebellions & $p$ (MWU) \\",
        r"\midrule",
    ]

    for (study_id, tr), runs in grouped.items():
        base_runs = grouped[(study_id, baselines[study_id])]
        surv = np.array([r["survival_pct"] for r in runs], dtype=float)
        base_surv = np.array([r["survival_pct"] for r in base_runs], dtype=float)
        trades = np.array([r["total_trades"] for r in runs], dtype=float)
        gini = np.array([r["final_gini"] for r in runs], dtype=float)
        stress = np.array([r["mean_stress"] for r in runs], dtype=float)
        reb = np.array([r["total_rebellions"] for r in runs], dtype=float)
        aid = np.array([r["total_aid_gifts"] for r in runs], dtype=float)
        red = np.array([r["total_redistributed"] for r in runs], dtype=float)
        ind_p = np.array([r["indirect_trades_pct"] for r in runs], dtype=float)
        wg = np.array([r["mean_wealth_goods_prod"] for r in runs], dtype=float)
        ws = np.array([r["mean_wealth_service_prod"] for r in runs], dtype=float)

        is_base = tr == baselines[study_id]
        p_t = 1.0 if is_base else welch_t_pvalue(surv, base_surv)
        p_mwu = 1.0 if is_base else mann_whitney_pvalue(surv, base_surv)

        mon_counts: Dict[str, int] = {}
        for r in runs:
            mon_counts[r["emergent_money"]] = mon_counts.get(r["emergent_money"], 0) + 1
        top_mon = max(mon_counts.items(), key=lambda kv: kv[1])[0]

        n_s = len(runs)
        ci95 = 1.96 * float(np.std(surv, ddof=1) / math.sqrt(n_s)) if n_s > 1 else 0.0
        row = {
            "study": study_id,
            "treatment": tr,
            "n_agents": runs[0]["n_agents"],
            "num_days": runs[0]["num_days"],
            "seeds": n_s,
            "surv_mean": round(float(np.mean(surv)), 2),
            "surv_sd": round(float(np.std(surv, ddof=1)) if n_s > 1 else 0.0, 2),
            "surv_ci95": round(ci95, 2),
            "surv_median": round(float(np.median(surv)), 2),
            "trades_mean": round(float(np.mean(trades)), 1),
            "indirect_pct_mean": round(float(np.mean(ind_p)), 1),
            "gini_mean": round(float(np.mean(gini)), 4),
            "gini_sd": round(float(np.std(gini, ddof=1)) if n_s > 1 else 0.0, 4),
            "stress_mean": round(float(np.mean(stress)), 4),
            "rebellions_mean": round(float(np.mean(reb)), 2),
            "aid_mean": round(float(np.mean(aid)), 2),
            "redist_mean": round(float(np.mean(red)), 1),
            "goods_prod_wealth": round(float(np.mean(wg)), 2),
            "service_prod_wealth": round(float(np.mean(ws)), 2),
            "p_welch_vs_base": round(p_t, 5),
            "p_mwu_vs_base": round(p_mwu, 5),
            "top_commodity_money": top_mon,
        }
        summary_rows.append(row)

        p_str = "-" if is_base else _fmt_p(p_mwu)
        md_lines.append(
            f"| {study_id} | {tr} | {row['n_agents']} | {n_s} | "
            f"{row['surv_mean']:.1f} ± {row['surv_sd']:.1f} | {row['trades_mean']:.0f} | "
            f"{row['gini_mean']:.3f} ± {row['gini_sd']:.3f} | {row['stress_mean']:.3f} | "
            f"{row['rebellions_mean']:.1f} | {row['aid_mean']:.1f} | {row['redist_mean']:.0f} | "
            f"{p_str} | {top_mon} |"
        )
        tr_tex = tr.replace("_", r"\_")
        tex_lines.append(
            f"{study_id} & {tr_tex} & {row['n_agents']} & {n_s} & "
            f"{row['surv_mean']:.1f} $\\pm$ {row['surv_sd']:.1f} & {row['trades_mean']:.0f} & "
            f"{row['gini_mean']:.3f} & {row['rebellions_mean']:.1f} & {p_str} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    sum_csv = out_root / "summary_stats.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    (out_root / "paper_tables.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_root / "paper_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    figs = _draw_journal_figures(grouped, out_root / "figures")

    # Script MATLAB ad alta definizione (300 DPI PDF/PNG) per tutte le figure del paper
    ml_dir = out_root / "matlab"
    ml_dir.mkdir(parents=True, exist_ok=True)
    (ml_dir / "plot_journal_results.m").write_text(
        "% plot_journal_results.m\n"
        "% Carica all_runs_raw.csv e summary_stats.csv e rigenera le figure del paper a 300 DPI (PNG & PDF)\n"
        "clear; clc; close all;\n"
        "baseDir = fileparts(fileparts(mfilename('fullpath')));\n"
        "figOutDir = fullfile(baseDir, 'figures');\n"
        "raw = readtable(fullfile(baseDir, 'all_runs_raw.csv'));\n"
        "sumTbl = readtable(fullfile(baseDir, 'summary_stats.csv'));\n"
        "disp(sumTbl(:, {'study','treatment','n_agents','seeds','surv_mean','surv_sd','gini_mean','rebellions_mean','p_mwu_vs_base'}));\n\n"
        "% --- Figure 1B & 1C: Study 1 Goods vs Services & Endogenous Money ---\n"
        "s1 = sumTbl(strcmp(sumTbl.study, 'Study1'), :);\n"
        "f1 = figure('Name', 'Study 1 Goods vs Services', 'Position', [60 60 1100 460], 'Color', 'w');\n"
        "subplot(1,2,1);\n"
        "bar([s1.surv_mean, s1.indirect_pct_mean]); grid on;\n"
        "set(gca, 'XTick', 1:height(s1), 'XTickLabel', strrep(s1.treatment, '_', '\\_'), 'XTickLabelRotation', 15);\n"
        "legend({'Survival (%)', 'Indirect Resales (%)'}, 'Location', 'best'); title('Study 1: Survival & Indirect Resales');\n"
        "subplot(1,2,2);\n"
        "bar([s1.goods_prod_wealth, s1.service_prod_wealth]); grid on;\n"
        "set(gca, 'XTick', 1:height(s1), 'XTickLabel', strrep(s1.treatment, '_', '\\_'), 'XTickLabelRotation', 15);\n"
        "legend({'Goods Producers', 'Service Producers'}, 'Location', 'best'); title('Study 1: Producer Wealth Gap');\n"
        "exportgraphics(f1, fullfile(figOutDir, 'matlab_fig1_study1.png'), 'Resolution', 300);\n"
        "exportgraphics(f1, fullfile(figOutDir, 'matlab_fig1_study1.pdf'), 'ContentType', 'vector');\n\n"
        "% --- Figure 3: Study 3 Institutional Ablation ---\n"
        "s3 = sumTbl(strcmp(sumTbl.study, 'Study3'), :);\n"
        "f3 = figure('Name', 'Study 3 Institutional Ablation', 'Position', [80 80 1200 520], 'Color', 'w');\n"
        "barh(s3.surv_mean); hold on;\n"
        "errorbar(s3.surv_mean, 1:height(s3), s3.surv_sd, 'horizontal', 'k.', 'LineWidth', 1.4);\n"
        "set(gca, 'YTick', 1:height(s3), 'YTickLabel', strrep(s3.treatment, '_', '\\_'));\n"
        "xlabel('Survival (%)'); title('Study 3: Institutional & Behavioral Ablation (Mean +- SD)'); grid on;\n"
        "exportgraphics(f3, fullfile(figOutDir, 'matlab_fig3_study3.png'), 'Resolution', 300);\n"
        "exportgraphics(f3, fullfile(figOutDir, 'matlab_fig3_study3.pdf'), 'ContentType', 'vector');\n\n"
        "% --- Figure 4: Study 4 Scalability N=100, 500, 1000 ---\n"
        "regimes = {'LaissezFaire', 'Altruism', 'Redistribution', 'Rebellion', 'RedistPlusReb'};\n"
        "s3_tr = {'S3_1_LaissezFaire', 'S3_2_Altruism', 'S3_3_Redistribution_12pct', 'S3_5_Rebellion_Only', 'S3_6_Redist12_Plus_Rebellion'};\n"
        "M_surv = zeros(5, 3); M_gini = zeros(5, 3);\n"
        "for i = 1:5\n"
        "    M_surv(i,1) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study3') & strcmp(sumTbl.treatment, s3_tr{i}));\n"
        "    M_surv(i,2) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study4_500') & strcmp(sumTbl.treatment, ['S4_500_' regimes{i}]));\n"
        "    M_surv(i,3) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study4_1000') & strcmp(sumTbl.treatment, ['S4_1000_' regimes{i}]));\n"
        "    M_gini(i,1) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study3') & strcmp(sumTbl.treatment, s3_tr{i}));\n"
        "    M_gini(i,2) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study4_500') & strcmp(sumTbl.treatment, ['S4_500_' regimes{i}]));\n"
        "    M_gini(i,3) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study4_1000') & strcmp(sumTbl.treatment, ['S4_1000_' regimes{i}]));\n"
        "end\n"
        "f4 = figure('Name', 'Study 4 Scalability', 'Position', [80 80 1200 480], 'Color', 'w');\n"
        "subplot(1,2,1); bar(M_surv); grid on; ylabel('Survival (%)'); title('Survival by Scale');\n"
        "set(gca, 'XTickLabel', regimes, 'XTickLabelRotation', 18); legend({'N=100','N=500','N=1000'}, 'Location', 'best');\n"
        "subplot(1,2,2); bar(M_gini); grid on; ylabel('Wealth Gini'); title('Inequality (Gini) by Scale');\n"
        "set(gca, 'XTickLabel', regimes, 'XTickLabelRotation', 18); legend({'N=100','N=500','N=1000'}, 'Location', 'best');\n"
        "exportgraphics(f4, fullfile(figOutDir, 'matlab_fig4_study4.png'), 'Resolution', 300);\n"
        "exportgraphics(f4, fullfile(figOutDir, 'matlab_fig4_study4.pdf'), 'ContentType', 'vector');\n",
        encoding="utf-8",
    )

    print("\n" + "\n".join(md_lines))
    print(f"\nOutput in: {out_root.resolve()}")
    print("Figure generate:", [p.name for p in figs])


def _load_raw_csv(out_root: Path = Path("outputs/journal_study")) -> List[Dict[str, Any]]:
    raw_rows: List[Dict[str, Any]] = []
    with (out_root / "all_runs_raw.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for col in ("n_agents", "num_days", "seed", "total_trades", "total_rebellions", "total_aid_gifts", "total_reconversions"):
                row[col] = int(row[col])
            for col in ("runtime_s", "survival_pct", "indirect_trades_pct", "final_gini", "mean_stress", "total_expropriated", "total_redistributed", "money_score", "mean_wealth_goods_prod", "mean_wealth_service_prod"):
                row[col] = float(row[col])
            raw_rows.append(row)
    return raw_rows


def rebuild_from_raw_csv(out_root: Path = Path("outputs/journal_study")) -> None:
    raw_rows = _load_raw_csv(out_root)
    curves_path = out_root / "study2_daily_curves.json"
    if curves_path.exists():
        saved_curves = json.loads(curves_path.read_text(encoding="utf-8"))
        for r in raw_rows:
            c_key = f"{r['treatment']}|{r['seed']}"
            if r["study"] == "Study2" and c_key in saved_curves:
                r["daily_surv_curve"] = saved_curves[c_key]
    _aggregate_and_export(raw_rows, out_root)


if __name__ == "__main__":
    import sys
    if "--rebuild-from-csv" in sys.argv:
        rebuild_from_raw_csv()
    elif "--append-missing" in sys.argv:
        run_all_journal_studies(append_missing=True)
    else:
        run_all_journal_studies()
