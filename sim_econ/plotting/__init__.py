"""Sottosistema di visualizzazione: PNG (Pillow/Matplotlib), SVG vettoriale puro e dashboard HTML interattiva."""

from pathlib import Path
from typing import List

from ..config import SimulationConfig
from ..models import SimulationHistory
from .html_dashboard import generate_html_dashboard
from .mpl_charts import generate_matplotlib_charts, is_matplotlib_available
from .png_charts import generate_all_png_charts, is_pillow_available
from .svg_charts import generate_all_svg_charts


def generate_all_plots(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
    prefer_matplotlib: bool = False,
) -> List[Path]:
    """
    Genera tutti i grafici disponibili nell'ambiente:
    - PNG con Pillow (se installato)
    - PNG con Matplotlib (se prefer_matplotlib=True o se Pillow non e installato ma Matplotlib si)
    - SVG vettoriali puri (sempre come fallback se nessuna libreria PNG e disponibile)
    - Dashboard HTML5 interattiva (sempre)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    pillow_ok = is_pillow_available()
    mpl_ok = is_matplotlib_available()

    if pillow_ok:
        generated.extend(generate_all_png_charts(history, config, out / "plots"))
    if mpl_ok and (prefer_matplotlib or not pillow_ok):
        generated.extend(generate_matplotlib_charts(history, config, out / ("plots_mpl" if pillow_ok else "plots")))
    if not pillow_ok and not mpl_ok:
        generated.extend(generate_all_svg_charts(history, config, out / "plots"))

    generated.append(generate_html_dashboard(history, config, out / "dashboard.html"))
    return generated


__all__ = [
    "generate_all_plots",
    "generate_all_png_charts",
    "generate_all_svg_charts",
    "generate_html_dashboard",
    "generate_matplotlib_charts",
    "is_matplotlib_available",
    "is_pillow_available",
]
