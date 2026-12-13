"""Backend opzionale basato su Matplotlib (attivo se matplotlib e installato nell'ambiente)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import List

from ..config import SimulationConfig
from ..models import SimulationHistory


def is_matplotlib_available() -> bool:
    return importlib.util.find_spec("matplotlib") is not None


def generate_matplotlib_charts(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
) -> List[Path]:
    """Genera figure Matplotlib ad alta qualita se la libreria e presente."""
    if not is_matplotlib_available():
        return []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x_days = history.steps / max(1, config.hours_per_day)
    is_service = [t == "service" for t in history.item_types]
    files: List[Path] = []

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    fig.suptitle(f"Simulazione Economica: {config.name}", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    for i, nm in enumerate(history.item_names):
        ls = "--" if is_service[i] else "-"
        ax.plot(x_days, history.total_available_by_item[:, i], linestyle=ls, label=f"{nm} ({'S' if is_service[i] else 'B'})")
    ax.set_title("Beni e Servizi Disponibili nel Tempo")
    ax.set_xlabel("Giorni")
    ax.set_ylabel("Quantita disponibile")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for i, nm in enumerate(history.item_names):
        ls = "--" if is_service[i] else "-"
        ax.plot(x_days, history.total_accumulated_by_item[:, i], linestyle=ls, label=nm)
    ax.set_title("Surplus Accumulato (Riserva di Valore)")
    ax.set_xlabel("Giorni")
    ax.set_ylabel("Surplus")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for i, nm in enumerate(history.item_names):
        ls = "--" if is_service[i] else "-"
        ax.plot(x_days, history.mean_desire_by_item[:, i], linestyle=ls, label=nm)
    ax.set_title("Livello Medio di 'Desiderio'")
    ax.set_xlabel("Giorni")
    ax.set_ylabel("Desiderio")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for i, nm in enumerate(history.item_names):
        if not is_service[i]:
            ax.plot(x_days, history.commodity_money_score[:, i], label=f"Moneta-merce: {nm}")
    ax2 = ax.twinx()
    ax2.plot(x_days, history.gini_wealth, color="black", linestyle=":", label="Gini")
    ax.set_title("Emergenza Moneta-Merce & Gini")
    ax.set_xlabel("Giorni")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    p_main = out / "overview_matplotlib.png"
    fig.savefig(p_main)
    plt.close(fig)
    files.append(p_main)
    return files
