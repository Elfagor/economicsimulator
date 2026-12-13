"""Generatore di dashboard HTML5 interattiva autonoma (zero dipendenze esterne)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from ..config import SimulationConfig
from ..metrics import summarize_history
from ..models import SimulationHistory


def _downsample_indices(n: int, max_pts: int = 900) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=int)
    idx = np.linspace(0, n - 1, max_pts, dtype=int)
    return np.unique(idx)


def generate_html_dashboard(
    history: SimulationHistory,
    config: SimulationConfig,
    output_path: str | Path,
) -> Path:
    """Crea una dashboard HTML interattiva con grafici multi-serie, filtri agenti/beni e grafo rete."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = summarize_history(history)
    idx = _downsample_indices(int(history.steps.size), max_pts=900)
    x_days = np.round(history.steps[idx] / max(1, config.hours_per_day), 3).tolist()

    def _round_mat(arr: np.ndarray) -> List[List[float]]:
        return np.round(arr[idx], 4).tolist()

    adj_edges: List[Dict[str, Any]] = []
    if history.final_adjacency is not None:
        n_ag = len(history.agent_names)
        for i in range(n_ag):
            for j in range(i + 1, n_ag):
                if history.final_adjacency[i, j]:
                    t_val = 1.0
                    if history.final_trust is not None:
                        t_val = 0.5 * (float(history.final_trust[i, j]) + float(history.final_trust[j, i]))
                    adj_edges.append({"a": i, "b": j, "trust": round(t_val, 3)})

    final_alive = history.alive_mask[-1].tolist() if history.steps.size else []
    final_strat = history.agent_strategy_code[-1].tolist() if history.steps.size else []

    payload = {
        "name": config.name,
        "summary": summary,
        "days": x_days,
        "itemNames": history.item_names,
        "itemTypes": history.item_types,
        "agentNames": history.agent_names,
        "availByItem": _round_mat(history.total_available_by_item),
        "accumByItem": _round_mat(history.total_accumulated_by_item),
        "meanDesireByItem": _round_mat(history.mean_desire_by_item),
        "maxDesireByItem": _round_mat(history.max_desire_by_item),
        "priceByItem": _round_mat(history.mean_price_index_by_item),
        "moneyScoreByItem": _round_mat(history.commodity_money_score),
        "producersByItem": history.active_producers_by_item[idx].tolist(),
        "wealthByAgent": _round_mat(history.agent_wealth_value),
        "aliveCount": history.alive_count[idx].tolist(),
        "gini": np.round(history.gini_wealth[idx], 4).tolist(),
        "tradesPerStep": history.trades_per_step[idx].tolist(),
        "meanStress": np.round(history.mean_stress[idx], 4).tolist() if history.mean_stress is not None else [0.0] * len(idx),
        "rebellionsPerStep": history.rebellions_per_step[idx].tolist() if history.rebellions_per_step is not None else [0] * len(idx),
        "finalAlive": final_alive,
        "finalStrategy": final_strat,
        "edges": adj_edges,
        "deaths": [
            {
                "step": d.step,
                "day": d.day,
                "agent": history.agent_names[d.agent_id],
                "cause": history.item_names[d.cause_item],
                "dt": round(d.deprivation_hours, 1),
            }
            for d in history.deaths[:80]
        ],
        "reconversions": [
            {
                "step": r.step,
                "agent": history.agent_names[r.agent_id],
                "old": history.item_names[r.old_item] if r.old_item is not None else "Nessuno",
                "new": history.item_names[r.new_item],
            }
            for r in history.reconversions[:80]
        ],
        "rebellions": [
            {
                "step": rb.step,
                "day": rb.day,
                "rebel": history.agent_names[rb.rebel_id],
                "target": history.agent_names[rb.target_id],
                "seized": round(rb.seized_units, 2),
                "stress": round(rb.stress, 2),
            }
            for rb in history.rebellions[:80]
        ],
        "sampleTrades": [
            {
                "day": tr.day,
                "hour": tr.hour,
                "buyer": history.agent_names[tr.buyer_id],
                "seller": history.agent_names[tr.seller_id],
                "bought": f"{tr.qty_bought:.2g} {history.item_names[tr.item_bought]}",
                "paid": f"{tr.qty_paid:.2g} {history.item_names[tr.item_paid]}",
                "ratio": round(tr.exchange_ratio, 3),
                "crisis": tr.buyer_crisis,
                "indirect": tr.is_indirect_resale,
            }
            for tr in history.trades[-60:]
        ],
    }

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Dashboard Simulazione Economica — {config.name}</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --card: #263348; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --border: #334155;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 18px 28px; background: #0b1220; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  header h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
  .badge {{ background: #1e3a5f; color: var(--accent); padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .tab {{ background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .tab.active {{ background: var(--accent); color: #082f49; border-color: var(--accent); }}
  .layout {{ display: grid; grid-template-columns: 280px 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  .sidebar {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; max-height: 620px; overflow-y: auto; }}
  .sidebar h3 {{ margin: 0 0 10px 0; font-size: 14px; color: var(--accent); }}
  .chk-row {{ display: flex; align-items: center; gap: 8px; padding: 4px 0; font-size: 13px; cursor: pointer; }}
  .swatch {{ width: 14px; height: 4px; border-radius: 2px; display: inline-block; }}
  .chart-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; position: relative; }}
  canvas {{ width: 100%; height: 480px; display: block; }}
  .tooltip {{ position: absolute; pointer-events: none; background: rgba(15,23,42,0.95); border: 1px solid var(--accent); padding: 8px 10px; border-radius: 6px; font-size: 12px; display: none; z-index: 10; max-width: 280px; }}
  .btn-small {{ background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 4px 8px; border-radius: 6px; font-size: 12px; cursor: pointer; margin-right: 6px; margin-bottom: 8px; }}
  .subgrid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-top: 18px; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; max-height: 360px; overflow-y: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--accent); position: sticky; top: 0; background: var(--panel); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Simulatore Economico — {config.name}</h1>
  </div>
  <div>
    <span class="badge">Linea continua = Beni | Tratteggiata = Servizi</span>
  </div>
</header>
<div class="container">
  <div class="kpi-grid" id="kpis"></div>
  <div class="tabs" id="tabs"></div>
  <div class="layout">
    <div class="sidebar">
      <h3>Serie visibili</h3>
      <div>
        <button class="btn-small" onclick="setAllSeries(true)">Tutte</button>
        <button class="btn-small" onclick="setAllSeries(false)">Nessuna</button>
        <button class="btn-small" onclick="filterType('good')">Solo Beni</button>
        <button class="btn-small" onclick="filterType('service')">Solo Servizi</button>
      </div>
      <div id="seriesList"></div>
    </div>
    <div class="chart-box">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong id="chartTitle"></strong>
        <label style="font-size:12px;color:var(--muted);cursor:pointer;">
          <input type="checkbox" id="logScale" onchange="drawCurrent()" /> Scala logaritmica (asse Y)
        </label>
      </div>
      <canvas id="mainCanvas"></canvas>
      <div id="tooltip" class="tooltip"></div>
    </div>
  </div>
  <div class="subgrid">
    <div class="panel">
      <h3 style="margin-top:0;font-size:15px;color:var(--accent);">Rete Sociale Finale &amp; Fiducia</h3>
      <canvas id="netCanvas" style="height:290px;"></canvas>
    </div>
    <div class="panel">
      <h3 style="margin-top:0;font-size:15px;color:var(--accent);">Ultimi Scambi Registrati (Baratto / Moneta-Merce)</h3>
      <table id="tradesTable"></table>
    </div>
    <div class="panel">
      <h3 style="margin-top:0;font-size:15px;color:var(--accent);">Eventi di Morte per Privazione &amp; Riconversioni</h3>
      <table id="eventsTable"></table>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(payload)};
const COLORS = ["#38bdf8","#f87171","#4ade80","#fb923c","#c084fc","#2dd4bf","#facc15","#f472b6","#a3e635","#94a3b8"];

const TABS = [
  {{ id: "avail", label: "Beni & Servizi Disponibili", mode: "item" }},
  {{ id: "accum", label: "Beni Accumulati (Surplus)", mode: "item" }},
  {{ id: "desireMean", label: "Livello Desiderio (Medio)", mode: "item" }},
  {{ id: "desireMax", label: "Picco Desiderio (Panico)", mode: "item" }},
  {{ id: "price", label: "Indice Prezzi Relativi", mode: "item" }},
  {{ id: "money", label: "Moneta-Merce Endogena", mode: "item" }},
  {{ id: "producers", label: "Produttori Attivi", mode: "item" }},
  {{ id: "wealth", label: "Ricchezza per Agente", mode: "agent" }},
  {{ id: "macro", label: "Macro (Vivi, Gini, Scambi)", mode: "macro" }}
];

let currentTab = TABS[0];
let visibleFlags = [];

function initKPIs() {{
  const s = DATA.summary;
  const items = [
    ["Agenti Vivi", `${{s.num_agents_final}} / ${{s.num_agents_initial}} (${{(s.survival_rate*100).toFixed(1)}}%)`],
    ["Scambi Totali", `${{s.total_trades}} (indiretti: ${{s.indirect_resale_trades}})`],
    ["Morti / Riconversioni", `${{s.total_deaths}} morti | ${{s.total_reconversions}} riconv.`],
    ["Aiuti / Ridistrib. / Ribell.", `${{s.total_aid_gifts}} doni | ${{s.total_redistributed_units.toFixed(0)}} rid. | ${{s.total_rebellions}} rib.`],
    ["Gini Ricchezza Finale", s.final_gini_wealth.toFixed(3)],
    ["Moneta-Merce Emergente", s.emergent_commodity_money ? `${{s.emergent_commodity_money}} (${{s.emergent_commodity_money_score.toFixed(2)}})` : "Nessuna / Baratto puro"]
  ];
  document.getElementById("kpis").innerHTML = items.map(([l,v]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`).join("");
}}

function getSeriesForTab(tab) {{
  if (tab.mode === "item") {{
    const map = {{
      avail: DATA.availByItem,
      accum: DATA.accumByItem,
      desireMean: DATA.meanDesireByItem,
      desireMax: DATA.maxDesireByItem,
      price: DATA.priceByItem,
      money: DATA.moneyScoreByItem,
      producers: DATA.producersByItem
    }};
    const mat = map[tab.id];
    return DATA.itemNames.map((nm, i) => ({{
      label: `${{nm}} (${{DATA.itemTypes[i] === "service" ? "Servizio" : "Bene"}})`,
      kind: DATA.itemTypes[i],
      dashed: DATA.itemTypes[i] === "service",
      values: mat.map(row => row[i]),
      color: COLORS[i % COLORS.length]
    }}));
  }}
  if (tab.mode === "agent") {{
    return DATA.agentNames.map((nm, i) => ({{
      label: nm,
      kind: "agent",
      dashed: false,
      values: DATA.wealthByAgent.map(row => row[i]),
      color: COLORS[i % COLORS.length]
    }}));
  }}
  return [
    {{ label: "Agenti vivi", kind: "macro", dashed: false, values: DATA.aliveCount, color: "#4ade80" }},
    {{ label: "Gini ricchezza (x100)", kind: "macro", dashed: true, values: DATA.gini.map(g => g * 100), color: "#fb923c" }},
    {{ label: "Stress medio (x100)", kind: "macro", dashed: true, values: DATA.meanStress.map(v => v * 100), color: "#f87171" }},
    {{ label: "Scambi / ora", kind: "macro", dashed: false, values: DATA.tradesPerStep, color: "#38bdf8" }},
    {{ label: "Ribellioni / ora", kind: "macro", dashed: false, values: DATA.rebellionsPerStep, color: "#c084fc" }}
  ];
}}

function selectTab(tabId) {{
  currentTab = TABS.find(t => t.id === tabId);
  document.querySelectorAll(".tab").forEach(el => el.classList.toggle("active", el.dataset.id === tabId));
  const series = getSeriesForTab(currentTab);
  visibleFlags = series.map((_, i) => currentTab.mode === "agent" ? i < 12 : true);
  renderSidebar(series);
  drawCurrent();
}}

function renderSidebar(series) {{
  const box = document.getElementById("seriesList");
  box.innerHTML = series.map((s, i) => `
    <label class="chk-row">
      <input type="checkbox" ${{visibleFlags[i] ? "checked" : ""}} onchange="visibleFlags[${{i}}]=this.checked;drawCurrent();" />
      <span class="swatch" style="background:${{s.color}};${{s.dashed ? 'border-top:2px dashed '+s.color+';background:transparent;' : ''}}"></span>
      <span>${{s.label}}</span>
    </label>
  `).join("");
}}

function setAllSeries(flag) {{
  visibleFlags = visibleFlags.map(() => flag);
  renderSidebar(getSeriesForTab(currentTab));
  drawCurrent();
}}

function filterType(kind) {{
  const series = getSeriesForTab(currentTab);
  visibleFlags = series.map(s => s.kind === kind);
  renderSidebar(series);
  drawCurrent();
}}

let lastPlotMeta = null;

function drawCurrent() {{
  document.getElementById("chartTitle").textContent = currentTab.label;
  const canvas = document.getElementById("mainCanvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const series = getSeriesForTab(currentTab).filter((_, i) => visibleFlags[i]);
  const pad = {{ l: 64, r: 22, t: 20, b: 36 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  ctx.strokeStyle = "#334155";
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  if (!series.length || !DATA.days.length) return;
  const logY = document.getElementById("logScale").checked;
  const tr = v => logY ? Math.log10(Math.max(1e-3, v) + 1) : v;

  let yMin = 0, yMax = 1e-6;
  series.forEach(s => s.values.forEach(v => {{
    const tv = tr(v);
    if (tv > yMax) yMax = tv;
  }}));
  if (yMax <= yMin) yMax = yMin + 1;
  yMax *= 1.08;

  const xMin = DATA.days[0], xMax = Math.max(xMin + 1e-6, DATA.days[DATA.days.length - 1]);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px system-ui";
  for (let i = 0; i <= 5; i++) {{
    const frac = i / 5;
    const yy = pad.t + ph - frac * ph;
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(pad.l + pw, yy); ctx.stroke();
    const rawVal = logY ? (Math.pow(10, yMin + frac * (yMax - yMin)) - 1) : (yMin + frac * (yMax - yMin));
    ctx.fillText(rawVal >= 100 ? rawVal.toFixed(0) : rawVal.toFixed(2), 6, yy + 4);
  }}
  for (let i = 0; i <= 6; i++) {{
    const frac = i / 6;
    const xx = pad.l + frac * pw;
    const dVal = xMin + frac * (xMax - xMin);
    ctx.fillText("G" + dVal.toFixed(1), xx - 10, H - 10);
  }}

  series.forEach(s => {{
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    if (s.dashed) ctx.setLineDash([7, 5]);
    ctx.beginPath();
    s.values.forEach((v, idx) => {{
      const sx = pad.l + ((DATA.days[idx] - xMin) / (xMax - xMin)) * pw;
      const sy = pad.t + ph - ((tr(v) - yMin) / (yMax - yMin)) * ph;
      if (idx === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }});
    ctx.stroke();
    ctx.restore();
  }});

  lastPlotMeta = {{ pad, pw, ph, xMin, xMax, series }};
}}

document.getElementById("mainCanvas").addEventListener("mousemove", (e) => {{
  if (!lastPlotMeta) return;
  const rect = e.target.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const {{ pad, pw, xMin, xMax, series }} = lastPlotMeta;
  const tip = document.getElementById("tooltip");
  if (mx < pad.l || mx > pad.l + pw) {{ tip.style.display = "none"; return; }}
  const targetDay = xMin + ((mx - pad.l) / pw) * (xMax - xMin);
  let bestIdx = 0, bestDist = 1e9;
  DATA.days.forEach((d, i) => {{
    const dist = Math.abs(d - targetDay);
    if (dist < bestDist) {{ bestDist = dist; bestIdx = i; }}
  }});
  const lines = series.slice(0, 10).map(s => `<div style="color:${{s.color}}">${{s.label}}: <b>${{s.values[bestIdx].toFixed(2)}}</b></div>`).join("");
  tip.innerHTML = `<div><b>Giorno ${{DATA.days[bestIdx]}}</b></div>${{lines}}`;
  tip.style.left = Math.min(rect.width - 260, mx + 14) + "px";
  tip.style.top = "36px";
  tip.style.display = "block";
}});
document.getElementById("mainCanvas").addEventListener("mouseleave", () => {{
  document.getElementById("tooltip").style.display = "none";
}});

function drawNetwork() {{
  const c = document.getElementById("netCanvas");
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  c.width = r.width * dpr; c.height = r.height * dpr;
  const ctx = c.getContext("2d"); ctx.scale(dpr, dpr);
  const n = DATA.agentNames.length;
  const cx = r.width / 2, cy = r.height / 2, rad = Math.min(r.width, r.height) * 0.39;
  const pts = DATA.agentNames.map((_, i) => {{
    const a = (2 * Math.PI * i) / Math.max(1, n) - Math.PI / 2;
    return [cx + rad * Math.cos(a), cy + rad * Math.sin(a)];
  }});
  DATA.edges.forEach(e => {{
    ctx.strokeStyle = e.trust >= 0.7 ? "rgba(74,222,128,0.45)" : (e.trust >= 0.4 ? "rgba(251,146,60,0.65)" : "rgba(248,113,113,0.85)");
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(pts[e.a][0], pts[e.a][1]); ctx.lineTo(pts[e.b][0], pts[e.b][1]); ctx.stroke();
  }});
  const sc = ["#38bdf8", "#fb923c", "#c084fc"];
  pts.forEach(([x, y], i) => {{
    const alive = DATA.finalAlive[i];
    ctx.fillStyle = alive ? sc[DATA.finalStrategy[i] || 0] : "#475569";
    ctx.beginPath(); ctx.arc(x, y, n <= 16 ? 8 : 5, 0, Math.PI * 2); ctx.fill();
    if (!alive) {{ ctx.strokeStyle = "#f87171"; ctx.lineWidth = 2; ctx.stroke(); }}
  }});
}}

function renderTables() {{
  const tRows = DATA.sampleTrades.slice().reverse().map(t => `
    <tr>
      <td>G${{t.day}} h${{t.hour}}</td>
      <td>${{t.buyer}}</td>
      <td>${{t.seller}}</td>
      <td>${{t.bought}}</td>
      <td>${{t.paid}}</td>
      <td>${{t.ratio}}${{t.indirect ? " [ind]" : ""}}${{t.crisis ? " [crisi]" : ""}}</td>
    </tr>`).join("");
  document.getElementById("tradesTable").innerHTML = `<tr><th>Tempo</th><th>Compratore</th><th>Venditore</th><th>Acquista</th><th>Paga</th><th>Ratio</th></tr>` + (tRows || "<tr><td colspan='6'>Nessuno scambio</td></tr>");

  const dRows = DATA.deaths.map(d => `<tr><td>Morte</td><td>G${{d.day}} (step ${{d.step}})</td><td>${{d.agent}}</td><td>Privazione ${{d.cause}} (Δt=${{d.dt}}h)</td></tr>`).join("");
  const rRows = DATA.reconversions.map(r => `<tr><td>Riconversione</td><td>step ${{r.step}}</td><td>${{r.agent}}</td><td>${{r.old}} → ${{r.new}}</td></tr>`).join("");
  const rbRows = (DATA.rebellions || []).map(rb => `<tr><td>Ribellione</td><td>G${{rb.day}} (step ${{rb.step}})</td><td>${{rb.rebel}}</td><td>Espropria ${{rb.seized}} unita a ${{rb.target}} (stress=${{rb.stress}})</td></tr>`).join("");
  document.getElementById("eventsTable").innerHTML = `<tr><th>Tipo</th><th>Quando</th><th>Agente</th><th>Dettaglio</th></tr>` + (dRows + rbRows + rRows || "<tr><td colspan='4'>Nessun evento critico registrato</td></tr>");
}}

document.getElementById("tabs").innerHTML = TABS.map(t => `<button class="tab" data-id="${{t.id}}" onclick="selectTab('${{t.id}}')">${{t.label}}</button>`).join("");
initKPIs();
selectTab(TABS[0].id);
drawNetwork();
renderTables();
window.addEventListener("resize", () => {{ drawCurrent(); drawNetwork(); }});
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out
