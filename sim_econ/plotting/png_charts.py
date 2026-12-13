"""Generatore di grafici PNG ad alta risoluzione senza dipendenze esterne (basato su Pillow)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..config import SimulationConfig
from ..models import SimulationHistory


def is_pillow_available() -> bool:
    return importlib.util.find_spec("PIL") is not None

# Palette accessibile e ad alto contrasto
PALETTE = [
    (31, 119, 180),   # Blu
    (214, 39, 40),    # Rosso
    (44, 160, 44),    # Verde
    (255, 127, 14),   # Arancione
    (148, 103, 189),  # Viola
    (23, 190, 207),   # Ciano
    (140, 86, 75),    # Marrone
    (227, 119, 194),  # Rosa
    (127, 127, 127),  # Grigio
    (188, 189, 34),   # Oliva
]


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _format_num(val: float) -> str:
    if not math.isfinite(val):
        return "inf"
    av = abs(val)
    if av >= 10000 or (0 < av < 0.01):
        return f"{val:.1e}"
    if av >= 100:
        return f"{val:.0f}"
    if av >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _draw_dashed_polyline(
    draw: Any,
    pts: List[Tuple[float, float]],
    color: Tuple[int, int, int],
    width: int = 3,
    dash_len: float = 12.0,
    gap_len: float = 8.0,
) -> None:
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash_len)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                fill=color,
                width=width,
            )
            pos += dash_len + gap_len


def _draw_line_panel(
    draw: Any,
    box: Tuple[int, int, int, int],
    x_vals: np.ndarray,
    series: Sequence[Tuple[str, np.ndarray, bool]],  # (label, y_values, is_dashed)
    title: str,
    y_label: str,
    x_label: str = "Tempo (giorni)",
    colors: Optional[List[Tuple[int, int, int]]] = None,
) -> None:
    x0, y0, x1, y1 = box
    pad_l, pad_r, pad_t, pad_b = 110, 260, 65, 75
    px0, py0 = x0 + pad_l, y0 + pad_t
    px1, py1 = x1 - pad_r, y1 - pad_b
    pw = max(10, px1 - px0)
    ph = max(10, py1 - py0)

    f_title = _font(26)
    f_axis = _font(18)
    f_tick = _font(15)
    f_leg = _font(16)

    # Sfondo pannello e titolo
    draw.rectangle([px0, py0, px1, py1], fill=(252, 253, 255), outline=(180, 190, 205), width=2)
    draw.text((px0, y0 + 8), title, fill=(25, 35, 50), font=f_title)

    if x_vals.size == 0 or not series:
        draw.text((px0 + 20, py0 + 20), "Nessun dato disponibile", fill=(120, 120, 120), font=f_axis)
        return

    all_y = np.concatenate([np.asarray(s[1], dtype=float) for s in series])
    finite_y = all_y[np.isfinite(all_y)]
    y_min = float(np.min(finite_y)) if finite_y.size else 0.0
    y_max = float(np.max(finite_y)) if finite_y.size else 1.0
    if y_min > 0:
        y_min = 0.0
    if math.isclose(y_max, y_min, rel_tol=1e-9, abs_tol=1e-9):
        y_max = y_min + 1.0
    else:
        y_max = y_max + 0.08 * (y_max - y_min)

    x_min = float(x_vals[0])
    x_max = float(x_vals[-1])
    if math.isclose(x_max, x_min):
        x_max = x_min + 1.0

    # Griglia e tick Y
    n_yticks = 5
    for i in range(n_yticks + 1):
        frac = i / n_yticks
        yy = py1 - frac * ph
        val = y_min + frac * (y_max - y_min)
        draw.line([(px0, yy), (px1, yy)], fill=(230, 235, 242), width=1)
        lbl = _format_num(val)
        draw.text((px0 - 12, yy - 9), lbl, fill=(70, 80, 95), font=f_tick, anchor="ra")

    # Griglia e tick X
    n_xticks = 6
    for i in range(n_xticks + 1):
        frac = i / n_xticks
        xx = px0 + frac * pw
        val = x_min + frac * (x_max - x_min)
        draw.line([(xx, py0), (xx, py1)], fill=(235, 240, 245), width=1)
        draw.text((xx, py1 + 10), _format_num(val), fill=(70, 80, 95), font=f_tick, anchor="ma")

    draw.text(((px0 + px1) / 2, py1 + 40), x_label, fill=(40, 50, 65), font=f_axis, anchor="ma")
    draw.text((px0, py0 - 24), y_label, fill=(70, 80, 95), font=f_tick)

    # Sottocampionamento intelligente se i punti sono molti per velocita e nitidezza
    n_pts = x_vals.size
    step_stride = max(1, n_pts // 1200)
    idx_slice = np.arange(0, n_pts, step_stride)
    if idx_slice[-1] != n_pts - 1:
        idx_slice = np.append(idx_slice, n_pts - 1)

    palette = colors if colors is not None else PALETTE
    leg_y = py0 + 8
    leg_x = px1 + 18

    for s_idx, (label, y_arr, is_dashed) in enumerate(series):
        col = palette[s_idx % len(palette)]
        pts: List[Tuple[float, float]] = []
        for idx in idx_slice:
            xv = float(x_vals[idx])
            yv = float(y_arr[idx])
            if not math.isfinite(yv):
                yv = y_max
            sx = px0 + ((xv - x_min) / (x_max - x_min)) * pw
            sy = py1 - ((yv - y_min) / (y_max - y_min)) * ph
            pts.append((sx, sy))

        if is_dashed:
            _draw_dashed_polyline(draw, pts, col, width=3)
        elif len(pts) >= 2:
            draw.line(pts, fill=col, width=3)

        # Voce legenda
        if leg_y + 24 <= py1:
            if is_dashed:
                _draw_dashed_polyline(draw, [(leg_x, leg_y + 10), (leg_x + 32, leg_y + 10)], col, width=3, dash_len=8, gap_len=5)
            else:
                draw.line([(leg_x, leg_y + 10), (leg_x + 32, leg_y + 10)], fill=col, width=4)
            short_lbl = label if len(label) <= 22 else label[:19] + "..."
            draw.text((leg_x + 40, leg_y), short_lbl, fill=(35, 45, 60), font=f_leg)
            leg_y += 28


def _save_multi_panel_chart(
    out_path: Path,
    main_title: str,
    panels: List[Dict],
    x_vals: np.ndarray,
) -> Path:
    from PIL import Image, ImageDraw

    width = 1600
    panel_h = 520
    header_h = 75
    height = header_h + len(panels) * panel_h + 25

    img = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.text((40, 22), main_title, fill=(15, 25, 40), font=_font(32))

    for idx, p in enumerate(panels):
        top = header_h + idx * panel_h
        _draw_line_panel(
            draw=draw,
            box=(20, top, width - 20, top + panel_h),
            x_vals=x_vals,
            series=p["series"],
            title=p["title"],
            y_label=p["y_label"],
            x_label=p.get("x_label", "Tempo (giorni)"),
        )

    img.save(out_path, format="PNG")
    return out_path


def _plot_heatmap_and_network(
    history: SimulationHistory,
    config: SimulationConfig,
    out_path: Path,
) -> Path:
    """Genera heatmap del desiderio medio per agente/tempo e grafo della rete sociale e fiducia."""
    from PIL import Image, ImageDraw

    width, height = 1600, 760
    img = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.text(
        (40, 22),
        f"Mappa Desiderio & Rete Sociale / Fiducia - {config.name}",
        fill=(15, 25, 40),
        font=_font(30),
    )

    # --- Sinistra: Heatmap desiderio medio tra item per (agente x tempo) ---
    hx0, hy0, hx1, hy1 = 150, 115, 820, 670
    draw.text((hx0, 78), "Desiderio medio per agente nel tempo", fill=(25, 35, 50), font=_font(24))
    draw.rectangle([hx0, hy0, hx1, hy1], fill=(255, 255, 255), outline=(180, 190, 205), width=2)

    n_steps = history.steps.size
    n_agents = len(history.agent_names)
    if n_steps > 0 and n_agents > 0:
        # Media desiderio sugli item per ogni (step, agente) -> (n_agents, bins)
        desire_agent = np.mean(history.desire_level, axis=2)  # (T, N)
        bins = min(n_steps, 120)
        edges = np.linspace(0, n_steps, bins + 1, dtype=int)
        mat = np.zeros((n_agents, bins), dtype=float)
        for b in range(bins):
            s0, s1 = edges[b], max(edges[b] + 1, edges[b + 1])
            mat[:, b] = np.mean(desire_agent[s0:s1, :], axis=0)

        vmax = max(1e-6, float(np.percentile(mat, 97)))
        cw = (hx1 - hx0) / bins
        ch = (hy1 - hy0) / n_agents
        for a in range(n_agents):
            for b in range(bins):
                val = min(1.0, mat[a, b] / vmax)
                # Scala blu chiaro -> giallo -> rosso acceso
                if val < 0.5:
                    t = val * 2.0
                    r = int(240 + 15 * t)
                    g = int(247 - 47 * t)
                    bl = int(255 - 155 * t)
                else:
                    t = (val - 0.5) * 2.0
                    r = int(255 - 40 * t)
                    g = int(200 - 165 * t)
                    bl = int(100 - 75 * t)
                x_a = hx0 + b * cw
                y_a = hy0 + a * ch
                draw.rectangle([x_a, y_a, x_a + cw + 1, y_a + ch + 1], fill=(r, g, bl))

        f_lbl = _font(13 if n_agents <= 24 else 10)
        step_lbl = 1 if n_agents <= 25 else max(1, n_agents // 20)
        for a in range(0, n_agents, step_lbl):
            nm = history.agent_names[a][:14]
            yy = hy0 + (a + 0.5) * ch
            draw.text((hx0 - 8, yy), nm, fill=(50, 60, 75), font=f_lbl, anchor="rm")
        draw.text(((hx0 + hx1) / 2, hy1 + 16), "Progressione temporale", fill=(50, 60, 75), font=_font(18), anchor="ma")

    # --- Destra: Grafo sociale finale con colori strategia e fiducia ---
    gx0, gy0, gx1, gy1 = 890, 115, 1550, 670
    draw.text((gx0, 78), "Rete sociale finale (verde=fiducia, rosso=sfiducia, X=morto)", fill=(25, 35, 50), font=_font(20))
    draw.rectangle([gx0, gy0, gx1, gy1], fill=(252, 253, 255), outline=(180, 190, 205), width=2)

    cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    rad = min(gx1 - gx0, gy1 - gy0) * 0.39
    coords: List[Tuple[float, float]] = []
    for a in range(n_agents):
        ang = 2.0 * math.pi * a / max(1, n_agents) - math.pi / 2.0
        coords.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))

    adj = history.final_adjacency
    trust = history.final_trust
    if adj is not None:
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                if adj[i, j]:
                    t_ij = 1.0
                    if trust is not None:
                        t_ij = 0.5 * (float(trust[i, j]) + float(trust[j, i]))
                    if t_ij >= 0.7:
                        col = (140, 195, 155)
                    elif t_ij >= 0.4:
                        col = (230, 185, 95)
                    else:
                        col = (220, 85, 85)
                    draw.line([coords[i], coords[j]], fill=col, width=2)

    strat_colors = {
        0: (31, 119, 180),   # Producer = Blu
        1: (255, 127, 14),   # Hoarder = Arancione
        2: (148, 103, 189),  # Intermediary = Viola
    }
    final_alive = history.alive_mask[-1] if n_steps > 0 else np.ones(n_agents, dtype=bool)
    final_strat = history.agent_strategy_code[-1] if n_steps > 0 else np.zeros(n_agents, dtype=int)
    node_r = 16 if n_agents <= 16 else 11

    for a in range(n_agents):
        px, py = coords[a]
        if final_alive[a]:
            col = strat_colors.get(int(final_strat[a]), (60, 130, 200))
            draw.ellipse([px - node_r, py - node_r, px + node_r, py + node_r], fill=col, outline=(255, 255, 255), width=2)
        else:
            draw.ellipse([px - node_r, py - node_r, px + node_r, py + node_r], fill=(210, 210, 215), outline=(140, 40, 40), width=2)
            draw.line([(px - node_r + 3, py - node_r + 3), (px + node_r - 3, py + node_r - 3)], fill=(180, 30, 30), width=2)
            draw.line([(px - node_r + 3, py + node_r - 3), (px + node_r - 3, py - node_r + 3)], fill=(180, 30, 30), width=2)

    # Legenda nodi
    draw.text((gx0 + 18, gy1 + 16), "Blu: Produttore | Arancione: Accaparratore | Viola: Intermediario", fill=(45, 55, 70), font=_font(16))

    img.save(out_path, format="PNG")
    return out_path


def generate_all_png_charts(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
) -> List[Path]:
    """Genera la suite completa di grafici PNG nella directory indicata (se Pillow e disponibile)."""
    if not is_pillow_available():
        return []
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x_days = history.steps / max(1, config.hours_per_day)
    is_service = [t == "service" for t in history.item_types]
    files: List[Path] = []

    # 1. Beni e servizi disponibili nel tempo
    files.append(
        _save_multi_panel_chart(
            out / "01_beni_servizi_disponibili.png",
            f"Disponibilita Beni e Servizi nel Tempo - {config.name} (tratteggio = servizi)",
            [
                {
                    "title": "Quantita totale disponibile nel sistema (beni vs servizi)",
                    "y_label": "Unita disponibili",
                    "series": [
                        (f"{nm} ({'S' if is_service[i] else 'B'})", history.total_available_by_item[:, i], is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                }
            ],
            x_days,
        )
    )

    # 2. Beni accumulati (surplus) nel tempo
    files.append(
        _save_multi_panel_chart(
            out / "02_beni_accumulati.png",
            f"Surplus Accumulato (Riserva di Valore) - {config.name}",
            [
                {
                    "title": "Surplus accumulato oltre il fabbisogno corrente (i servizi scadono a mezzanotte)",
                    "y_label": "Surplus accumulato",
                    "series": [
                        (f"{nm} ({'S' if is_service[i] else 'B'})", history.total_accumulated_by_item[:, i], is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                }
            ],
            x_days,
        )
    )

    # 3. Livello di desiderio nel tempo (medio e massimo)
    files.append(
        _save_multi_panel_chart(
            out / "03_livello_desiderio.png",
            f"Livello di 'Desiderio' e Urgenza Biologica - {config.name}",
            [
                {
                    "title": "Livello medio di desiderio per bene/servizio (agenti vivi)",
                    "y_label": "Desiderio medio",
                    "series": [
                        (f"{nm} ({'S' if is_service[i] else 'B'})", history.mean_desire_by_item[:, i], is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                },
                {
                    "title": "Picco massimo di desiderio (panico d'acquisto vicino a z)",
                    "y_label": "Desiderio max",
                    "series": [
                        (f"{nm} ({'S' if is_service[i] else 'B'})", history.max_desire_by_item[:, i], is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                },
            ],
            x_days,
        )
    )

    # 4. Indice prezzi e Moneta-merce endogena
    files.append(
        _save_multi_panel_chart(
            out / "04_prezzi_e_moneta_merce.png",
            f"Prezzi Relativi ed Emergenza Moneta-Merce Endogena - {config.name}",
            [
                {
                    "title": "Indice di prezzo / offerta media per bene e servizio",
                    "y_label": "Valore scambio",
                    "series": [
                        (f"{nm} ({'S' if is_service[i] else 'B'})", history.mean_price_index_by_item[:, i], is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                },
                {
                    "title": "Punteggio di moneta-merce endogena (solo beni durevoli)",
                    "y_label": "Score moneta-merce",
                    "series": [
                        (nm, history.commodity_money_score[:, i], False)
                        for i, nm in enumerate(history.item_names)
                        if not is_service[i]
                    ],
                },
            ],
            x_days,
        )
    )

    # 5. Dinamica demografica, Gini e scambi
    files.append(
        _save_multi_panel_chart(
            out / "05_dinamica_macro_sociale.png",
            f"Dinamica Macro-Sociale: Sopravvivenza, Disuguaglianza e Scambi - {config.name}",
            [
                {
                    "title": "Agenti vivi e produttori attivi per item",
                    "y_label": "Conteggio agenti",
                    "series": [("Agenti vivi totali", history.alive_count.astype(float), False)]
                    + [
                        (f"Prod. {nm}", history.active_producers_by_item[:, i].astype(float), is_service[i])
                        for i, nm in enumerate(history.item_names)
                    ],
                },
                {
                    "title": "Coefficiente di Gini della ricchezza e scambi orari",
                    "y_label": "Gini / Volume scambi",
                    "series": [
                        ("Gini ricchezza", history.gini_wealth, False),
                        ("Scambi per ora", history.trades_per_step.astype(float), True),
                    ],
                },
            ],
            x_days,
        )
    )

    # 6. Ricchezza individuale nel tempo (fino ai primi 10 agenti per leggibilita)
    n_ag = len(history.agent_names)
    if n_ag <= 10:
        ag_indices = list(range(n_ag))
    else:
        final_w = history.agent_wealth_value[-1] if history.steps.size else np.zeros(n_ag)
        order = np.argsort(final_w)[::-1]
        # Mostra i 5 piu ricchi e i 5 piu poveri
        ag_indices = list(order[:5]) + list(order[-5:])
        ag_indices = list(dict.fromkeys(int(i) for i in ag_indices))

    files.append(
        _save_multi_panel_chart(
            out / "06_ricchezza_agenti.png",
            f"Andamento Ricchezza Individuale degli Agenti - {config.name}",
            [
                {
                    "title": "Ricchezza stimata ai prezzi correnti (agenti rappresentativi)",
                    "y_label": "Ricchezza",
                    "series": [
                        (history.agent_names[i], history.agent_wealth_value[:, i], False)
                        for i in ag_indices
                    ],
                }
            ],
            x_days,
        )
    )

    # 7. Heatmap desiderio & Grafo sociale
    files.append(_plot_heatmap_and_network(history, config, out / "07_heatmap_e_rete.png"))

    return files
