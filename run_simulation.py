"""Entry point CLI (e GUI opzionale) per il simulatore economico agent-based."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from sim_econ.config import SimulationConfig
from sim_econ.engine import SimulationEngine
from sim_econ.exporters import export_csv_json, export_matlab_bundle
from sim_econ.metrics import summarize_history
from sim_econ.plotting import generate_all_plots
from sim_econ.presets import PRESETS, build_parametric_scenario


def _run_one(cfg: SimulationConfig, out_root: Path, export_matlab: bool) -> Path:
    out_dir = out_root / cfg.name
    engine = SimulationEngine(cfg)
    history = engine.run()
    summary = summarize_history(history)

    generate_all_plots(history, cfg, out_dir)
    export_csv_json(history, cfg, out_dir)
    if export_matlab:
        export_matlab_bundle(history, cfg, out_dir)

    print(f"\n=== Risultati [{cfg.name}] ===")
    print(f"Agenti vivi finali: {summary['num_agents_final']}/{summary['num_agents_initial']} ({summary['survival_rate']*100:.1f}%)")
    print(f"Scambi totali:      {summary['total_trades']} (rivendite indirette: {summary['indirect_resale_trades']}, in crisi: {summary['crisis_trades']})")
    print(f"Morti / Riconvers.: {summary['total_deaths']} / {summary['total_reconversions']}")
    print(f"Aiuti / Ridistrib.: {summary['total_aid_gifts']} doni / {summary['total_redistributed_units']:.1f} unita")
    print(f"Ribellioni / Espr.: {summary['total_rebellions']} eventi / {summary['total_expropriated_units']:.1f} unita (stress medio={summary['mean_stress']:.3f})")
    print(f"Gini ricchezza:     {summary['final_gini_wealth']:.3f}")
    print(f"Moneta-merce emerg: {summary['emergent_commodity_money']} (score={summary['emergent_commodity_money_score']:.3f})")
    print(f"Output salvato in:  {out_dir.resolve()}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulatore economico agent-based (Beni vs Servizi, Urgenza Biologica, Reti Sociali, MATLAB export)."
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="stationary_1111", help="Scenario predefinito da eseguire")
    parser.add_argument("--all-presets", action="store_true", help="Esegue tutti i preset in sequenza")
    parser.add_argument("--config", type=str, default=None, help="Percorso a file JSON di configurazione personalizzato")
    parser.add_argument("--custom", action="store_true", help="Genera uno scenario parametrico custom con --agents/--goods/--services")
    parser.add_argument("--days", type=int, default=None, help="Numero di giorni simulati")
    parser.add_argument("--seed", type=int, default=None, help="Seed casuale")
    parser.add_argument("--agents", type=int, default=12, help="Numero agenti (modalita --custom)")
    parser.add_argument("--goods", type=int, default=3, help="Numero beni (modalita --custom)")
    parser.add_argument("--services", type=int, default=3, help="Numero servizi (modalita --custom)")
    parser.add_argument("--prod-qty", type=float, default=10.0, help="Produzione per giorno (modalita --custom)")
    parser.add_argument("--req-qty", type=float, default=1.0, help="Fabbisogno per item (modalita --custom)")
    parser.add_argument("--z-hours", type=float, default=72.0, help="Tempo privazione max z in ore (modalita --custom)")
    parser.add_argument("--good-shelf-life", type=str, default="inf", help="Durata deperimento beni in giorni es. 1,2,3,100 o inf (modalita --custom)")
    parser.add_argument("--urgency-mode", choices=["hyperbolic", "constant"], default=None, help="Override modalita urgenza")
    parser.add_argument("--topology", choices=["complete", "erdos_renyi", "watts_strogatz", "barabasi_albert", "ring"], default=None)
    parser.add_argument("--central-market", action="store_true", help="Forza mercato centrale invece di rete locale")
    parser.add_argument("--altruism", action="store_true", help="Attiva aiuto reciproco verso vicini in crisi")
    parser.add_argument("--redistribute", action="store_true", help="Attiva ridistribuzione progressiva della ricchezza")
    parser.add_argument("--rebellion", action="store_true", help="Attiva ribellione ed espropriazione sotto stress")
    parser.add_argument("--no-matlab", action="store_true", help="Disabilita export bundle MATLAB")
    parser.add_argument("--output", type=str, default="outputs", help="Directory di output")
    parser.add_argument("--gui", action="store_true", help="Avvia l'interfaccia grafica Tkinter")

    args = parser.parse_args()
    if args.gui:
        from sim_econ.gui import launch_gui
        launch_gui(args.output)
        return

    out_root = Path(args.output)
    configs: List[SimulationConfig] = []

    if args.config:
        configs.append(SimulationConfig.load_json(args.config))
    elif args.all_presets:
        for name, fn in PRESETS.items():
            cfg = fn(num_days=args.days) if args.days is not None else fn()
            configs.append(cfg)
    elif args.custom:
        configs.append(
            build_parametric_scenario(
                num_agents=args.agents,
                num_goods=args.goods,
                num_services=args.services,
                production_qty=args.prod_qty,
                requirement_qty=args.req_qty,
                deprivation_hours_z=args.z_hours,
                good_shelf_life_days=SimulationConfig._parse_optional_inf(args.good_shelf_life),
                num_days=args.days if args.days is not None else 25,
                central_market=args.central_market,
                urgency_mode=args.urgency_mode or "hyperbolic",
                seed=args.seed if args.seed is not None else 42,
            )
        )
    else:
        fn = PRESETS[args.preset]
        cfg = fn(num_days=args.days) if args.days is not None else fn()
        configs.append(cfg)

    for cfg in configs:
        if args.days is not None:
            cfg.num_days = args.days
        if args.seed is not None:
            cfg.seed = args.seed
        if args.urgency_mode is not None:
            cfg.urgency_mode = args.urgency_mode
        if args.topology is not None:
            cfg.network_topology = args.topology
        if args.central_market:
            cfg.central_market = True
        if args.altruism:
            cfg.enable_altruism = True
        if args.redistribute:
            cfg.enable_wealth_redistribution = True
        if args.rebellion:
            cfg.enable_rebellion = True
        _run_one(cfg, out_root, export_matlab=not args.no_matlab)


if __name__ == "__main__":
    main()
