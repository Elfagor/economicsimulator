"""Generatore SVG vettoriale puro (zero dipendenze esterne, fallback garantito)."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import List, Sequence, Tuple
import numpy as np

from ..config import SimulationConfig
from ..models import SimulationHistory

PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
    "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
]


def _write_svg_line_chart(
    out_path: Path,
    title: str,
    y_label: str,
    x_vals: np.ndarray,
    series: Sequence[Tuple[str, np.ndarray, bool]],
) -> Path:
    W, H = 1200, 480
    pl, pr, pt, pb = 80, 220, 55, 55
    pw, ph = W - pl - pr, H - pt - pb

    all_y = np.concatenate([np.asarray(s[1], dtype=float) for s in series]) if series else np.array([0.0, 1.0])
    fin = all_y[np.isfinite(all_y)]
    ymin = min(0.0, float(np.min(fin))) if fin.size else 0.0
    ymax = float(np.max(fin)) if fin.size else 1.0
    if math.isclose(ymax, ymin):
        ymax = ymin + 1.0
    else:
        ymax += 0.08 * (ymax - ymin)

    xmin = float(x_vals[0]) if x_vals.size else 0.0
    xmax = float(x_vals[-1]) if x_vals.size else 1.0
    if math.isclose(xmax, xmin):
        xmax = xmin + 1.0

    stride = max(1, x_vals.size // 900)
    idx = np.arange(0, x_vals.size, stride)
    if x_vals.size > 0 and idx[-1] != x_vals.size - 1:
        idx = np.append(idx, x_vals.size - 1)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#f8fafc;font-family:Segoe UI,Arial,sans-serif;">',
        f'<text x="{pl}" y="30" font-size="20" font-weight="bold" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="{pl}" y="{pt - 8}" font-size="12" fill="#475569">{html.escape(y_label)}</text>',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
    ]

    for i in range(6):
        f = i / 5.0
        yy = pt + ph - f * ph
        yv = ymin + f * (ymax - ymin)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.2f}</text>')

    for i in range(7):
        f = i / 6.0
        xx = pl + f * pw
        xv = xmin + f * (xmax - xmin)
        parts.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pt + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{xv:.1f}g</text>')

    for s_idx, (label, y_arr, dashed) in enumerate(series):
        col = PALETTE[s_idx % len(PALETTE)]
        pts_str = " ".join(
            f"{pl + ((float(x_vals[k]) - xmin) / (xmax - xmin)) * pw:.1f},"
            f"{pt + ph - ((float(y_arr[k]) if math.isfinite(float(y_arr[k])) else ymax - ymin) - ymin) / (ymax - ymin) * ph:.1f}"
            for k in idx
        )
        dash_attr = ' stroke-dasharray="8,5"' if dashed else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2"{dash_attr} points="{pts_str}"/>')

        ly = pt + 14 + s_idx * 22
        lx = pl + pw + 14
        if ly < pt + ph:
            parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
            parts.append(f'<text x="{lx + 30}" y="{ly + 4}" font-size="12" fill="#1e293b">{html.escape(label[:22])}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def generate_all_svg_charts(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
) -> List[Path]:
    """Genera i principali grafici in formato SVG puro (zero dipendenze)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x_days = history.steps / max(1, config.hours_per_day)
    is_s = [t == "service" for t in history.item_types]

    charts = [
        ("01_beni_servizi_disponibili.svg", f"Disponibilita Beni & Servizi - {config.name}", "Unita",
         [(f"{nm} ({'S' if is_s[i] else 'B'})", history.total_available_by_item[:, i], is_s[i]) for i, nm in enumerate(history.item_names)]),
        ("02_beni_accumulati.svg", f"Surplus Accumulato - {config.name}", "Surplus",
         [(f"{nm} ({'S' if is_s[i] else 'B'})", history.total_accumulated_by_item[:, i], is_s[i]) for i, nm in enumerate(history.item_names)]),
        ("03_livello_desiderio.svg", f"Livello Medio di Desiderio - {config.name}", "Desiderio",
         [(f"{nm} ({'S' if is_s[i] else 'B'})", history.mean_desire_by_item[:, i], is_s[i]) for i, nm in enumerate(history.item_names)]),
        ("04_prezzi_e_moneta_merce.svg", f"Score Moneta-Merce Endogena - {config.name}", "Score",
         [(nm, history.commodity_money_score[:, i], False) for i, nm in enumerate(history.item_names) if not is_s[i]]),
        ("05_dinamica_macro_sociale.svg", f"Sopravvivenza & Scambi - {config.name}", "Conteggio",
         [("Agenti vivi", history.alive_count.astype(float), False), ("Scambi/ora", history.trades_per_step.astype(float), True)]),
    ]
    return [_write_svg_line_chart(out / fn, ttl, yl, x_days, ser) for fn, ttl, yl, ser in charts if ser]
