"""Interfaccia grafica Tkinter a 3 schede:
1. Impostazioni generali & gestione scenari/preset
2. Fine tuning capacita ON/OFF
3. Configurazione dettagliata dei singoli agenti (aggiunta, rimozione, modifica)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from .config import SimulationConfig
from .engine import SimulationEngine
from .exporters import export_csv_json, export_matlab_bundle
from .metrics import summarize_history
from .models import AgentSpec, AgentStrategy, ItemSpec, ItemType
from .plotting import generate_all_plots
from .presets import PRESETS, build_parametric_scenario


def _discover_json_presets(presets_dir: Path) -> dict[str, Path]:
    """Scopre eventuali file .json salvati nella cartella presets/."""
    found: dict[str, Path] = {}
    if presets_dir.is_dir():
        for p in sorted(presets_dir.glob("*.json")):
            found[f"[JSON] {p.stem}"] = p
    return found


def _fmt_inf(val: float) -> str:
    if not math.isfinite(val):
        return "inf"
    return str(int(val)) if float(val).is_integer() else f"{val:g}"


def launch_gui(
    default_output_root: str = "outputs",
    default_presets_dir: str = "presets",
    _blocking: bool = True,
) -> tk.Tk:
    """Avvia la finestra Tkinter a 3 schede per configurare, modificare e lanciare simulazioni."""
    root = tk.Tk()
    root.title("Simulatore Economico Agent-Based")

    presets_dir = Path(default_presets_dir)
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill=tk.BOTH, expand=True)

    ttk.Label(
        frm,
        text="Simulatore Mercato, Beni vs Servizi, Urgenza Biologica, Aiuto & Reti Sociali",
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w", pady=(0, 6))

    # Stato centrale unificato: Pagina 1 + Pagina 2 + Pagina 3 lavorano su active_config[0]
    active_config: list[SimulationConfig] = [PRESETS["stationary_1111"]()]
    last_out_dir: list[Path | None] = [None]
    json_preset_map: dict[str, Path] = {}
    selected_agent_idx: list[int | None] = [None]
    selected_item_row_id: list[int | None] = [None]
    _suppress_item_commit = [False]

    # --- Variabili Pagina 1 (Impostazioni Generali Simulazione) ---
    preset_var = tk.StringVar(value="stationary_1111")
    source_status_var = tk.StringVar(value="Scenario attivo: stationary_1111 (preset)")
    sim_name_var = tk.StringVar(value="stationary_1111")
    run_folder_var = tk.StringVar(value="")
    days_var = tk.IntVar(value=15)
    hours_day_var = tk.IntVar(value=24)
    seed_var = tk.IntVar(value=42)
    prod_sched_var = tk.StringVar(value="start_of_day")
    cons_mode_var = tk.StringVar(value="eod_only")
    matlab_var = tk.BooleanVar(value=True)
    open_dash_var = tk.BooleanVar(value=True)

    # Generatore Nuova Simulazione (in Pagina 1)
    new_agents_var = tk.IntVar(value=8)
    new_goods_var = tk.IntVar(value=2)
    new_services_var = tk.IntVar(value=2)
    new_shelf_var = tk.StringVar(value="inf")

    # --- Variabili Pagina 2 (Fine Tuning ON/OFF) ---
    resell_goods_var = tk.BooleanVar(value=True)
    serv_prod_only_var = tk.BooleanVar(value=True)
    serv_expire_var = tk.BooleanVar(value=True)
    serv_eod_disc_var = tk.BooleanVar(value=True)
    good_decay_var = tk.BooleanVar(value=True)
    fractional_var = tk.BooleanVar(value=False)
    comm_money_var = tk.BooleanVar(value=True)
    comm_sens_var = tk.DoubleVar(value=0.85)

    bid_esc_var = tk.BooleanVar(value=True)
    bid_ess_only_var = tk.BooleanVar(value=False)
    bid_relax_var = tk.BooleanVar(value=True)
    ask_adapt_var = tk.BooleanVar(value=True)
    depr_death_var = tk.BooleanVar(value=True)
    norm_z_var = tk.BooleanVar(value=True)
    urg_var = tk.StringVar(value="hyperbolic")
    x0_var = tk.DoubleVar(value=0.05)
    alpha_var = tk.DoubleVar(value=1.2)

    predation_var = tk.BooleanVar(value=True)
    withhold_var = tk.BooleanVar(value=True)
    hoard_buy_var = tk.BooleanVar(value=True)
    arbitrage_var = tk.BooleanVar(value=True)
    altruism_var = tk.BooleanVar(value=False)
    altruism_frac_var = tk.DoubleVar(value=0.25)
    redist_var = tk.BooleanVar(value=False)
    redist_rate_var = tk.DoubleVar(value=0.15)
    redist_int_var = tk.IntVar(value=1)
    rebel_var = tk.BooleanVar(value=False)
    rebel_thresh_var = tk.DoubleVar(value=0.55)
    rebel_seize_var = tk.DoubleVar(value=0.40)
    rebel_ineq_w_var = tk.DoubleVar(value=0.45)

    local_net_var = tk.BooleanVar(value=True)
    referrals_var = tk.BooleanVar(value=True)
    reputation_var = tk.BooleanVar(value=True)
    topo_var = tk.StringVar(value="watts_strogatz")
    k_nbr_var = tk.IntVar(value=3)

    reconv_var = tk.BooleanVar(value=True)
    reconv_serv_var = tk.BooleanVar(value=True)
    reconv_dying_var = tk.BooleanVar(value=True)
    reconv_trig_var = tk.DoubleVar(value=2.2)
    reconv_hrs_var = tk.IntVar(value=48)
    learn_var = tk.BooleanVar(value=True)
    learn_mode_var = tk.StringVar(value="evolutionary")
    learn_int_var = tk.IntVar(value=3)

    # --- Variabili Pagina 3 (Singolo Agente) ---
    ag_name_var = tk.StringVar(value="")
    ag_strat_var = tk.StringVar(value="producer")
    ag_prod_item_var = tk.StringVar(value="Nessuno")
    ag_prod_qty_var = tk.DoubleVar(value=4.0)
    ag_prod_int_var = tk.IntVar(value=24)
    ag_prod_hour_var = tk.IntVar(value=0)
    ag_hoard_days_var = tk.DoubleVar(value=0.0)
    ag_markup_var = tk.DoubleVar(value=0.0)
    ag_reconv_sens_var = tk.DoubleVar(value=1.0)
    ag_rebel_prop_var = tk.DoubleVar(value=0.35)

    # Variabili riga item selezionato per quell'agente
    row_item_label_var = tk.StringVar(value="Seleziona un bene/servizio sopra")
    row_init_inv_var = tk.DoubleVar(value=0.0)
    row_cons_qty_var = tk.DoubleVar(value=1.0)
    row_cons_per_var = tk.IntVar(value=24)
    row_z_var = tk.StringVar(value="48")

    # =====================================================================
    # Helper sincronizzazione Bidirezionale UI <-> active_config
    # =====================================================================
    def _refresh_preset_values() -> list[str]:
        json_preset_map.clear()
        json_preset_map.update(_discover_json_presets(presets_dir))
        return list(PRESETS.keys()) + list(json_preset_map.keys())

    def _item_choice_labels(cfg: SimulationConfig) -> list[str]:
        return ["Nessuno"] + [f"{it.item_id}: {it.name} ({'S' if it.item_type == ItemType.SERVICE else 'B'})" for it in cfg.items]

    def _sync_ui_from_config(cfg: SimulationConfig, status_text: str | None = None) -> None:
        active_config[0] = cfg
        if status_text:
            source_status_var.set(status_text)

        # Tab 1 (generale)
        sim_name_var.set(cfg.name)
        days_var.set(cfg.num_days)
        hours_day_var.set(cfg.hours_per_day)
        seed_var.set(cfg.seed)
        prod_sched_var.set(cfg.production_schedule)
        cons_mode_var.set(cfg.consumption_mode)

        # Tab 2 (fine tuning)
        resell_goods_var.set(cfg.resell_goods_by_anyone)
        serv_prod_only_var.set(cfg.services_producer_only)
        serv_expire_var.set(cfg.services_expire_eod)
        serv_eod_disc_var.set(cfg.enable_service_eod_discount)
        good_decay_var.set(cfg.apply_good_durability_eod)
        fractional_var.set(cfg.allow_fractional_quantities)
        comm_money_var.set(cfg.enable_commodity_money)
        comm_sens_var.set(cfg.commodity_money_sensitivity)

        bid_esc_var.set(cfg.enable_bid_escalation)
        bid_ess_only_var.set(cfg.bid_escalation_essentials_only)
        bid_relax_var.set(cfg.enable_bid_relaxation)
        ask_adapt_var.set(cfg.enable_ask_price_adaptation)
        depr_death_var.set(cfg.enable_deprivation_death)
        norm_z_var.set(cfg.urgency_normalize_by_z)
        urg_var.set(cfg.urgency_mode)
        x0_var.set(cfg.base_bid_increment_x0)
        alpha_var.set(cfg.urgency_alpha)

        predation_var.set(cfg.enable_scarcity_predation)
        withhold_var.set(cfg.hoarder_withhold_in_peace)
        hoard_buy_var.set(cfg.enable_hoarding_purchases)
        arbitrage_var.set(cfg.enable_intermediary_arbitrage)
        altruism_var.set(cfg.enable_altruism)
        altruism_frac_var.set(cfg.altruism_gift_fraction)
        redist_var.set(cfg.enable_wealth_redistribution)
        redist_rate_var.set(cfg.redistribution_rate)
        redist_int_var.set(cfg.redistribution_interval_days)
        rebel_var.set(cfg.enable_rebellion)
        rebel_thresh_var.set(cfg.rebellion_stress_threshold)
        rebel_seize_var.set(cfg.rebellion_seize_fraction)
        rebel_ineq_w_var.set(cfg.rebellion_inequality_weight)

        local_net_var.set(not cfg.central_market)
        referrals_var.set(cfg.enable_referrals)
        reputation_var.set(cfg.enable_reputation)
        topo_var.set(cfg.network_topology)
        k_nbr_var.set(cfg.neighbors_contacted_per_hour)

        reconv_var.set(cfg.enable_reconversion)
        reconv_serv_var.set(cfg.reconversion_allow_services)
        reconv_dying_var.set(cfg.reconversion_on_dying_producer)
        reconv_trig_var.set(cfg.reconversion_price_trigger)
        reconv_hrs_var.set(cfg.reconversion_base_hours)
        learn_var.set(cfg.enable_learning)
        learn_mode_var.set(cfg.learning_mode)
        learn_int_var.set(cfg.learning_interval_days)

        # Tab 3 (lista agenti)
        ag_prod_combo["values"] = _item_choice_labels(cfg)
        _refresh_agent_list(select_idx=0 if cfg.agents else None)

    def _apply_tab1_and_tab2_to_config(cfg: SimulationConfig) -> None:
        cfg.name = sim_name_var.get().strip() or cfg.name or "simulazione"
        cfg.num_days = max(1, int(days_var.get()))
        cfg.hours_per_day = max(1, int(hours_day_var.get()))
        cfg.seed = int(seed_var.get())
        cfg.production_schedule = prod_sched_var.get()
        cfg.consumption_mode = cons_mode_var.get()

        cfg.resell_goods_by_anyone = bool(resell_goods_var.get())
        cfg.services_producer_only = bool(serv_prod_only_var.get())
        cfg.services_expire_eod = bool(serv_expire_var.get())
        cfg.enable_service_eod_discount = bool(serv_eod_disc_var.get())
        cfg.apply_good_durability_eod = bool(good_decay_var.get())
        cfg.allow_fractional_quantities = bool(fractional_var.get())
        cfg.enable_commodity_money = bool(comm_money_var.get())
        cfg.commodity_money_sensitivity = float(comm_sens_var.get())

        cfg.enable_bid_escalation = bool(bid_esc_var.get())
        cfg.bid_escalation_essentials_only = bool(bid_ess_only_var.get())
        cfg.enable_bid_relaxation = bool(bid_relax_var.get())
        cfg.enable_ask_price_adaptation = bool(ask_adapt_var.get())
        cfg.enable_deprivation_death = bool(depr_death_var.get())
        cfg.urgency_normalize_by_z = bool(norm_z_var.get())
        cfg.urgency_mode = urg_var.get()
        cfg.base_bid_increment_x0 = float(x0_var.get())
        cfg.urgency_alpha = float(alpha_var.get())

        cfg.enable_scarcity_predation = bool(predation_var.get())
        cfg.hoarder_withhold_in_peace = bool(withhold_var.get())
        cfg.enable_hoarding_purchases = bool(hoard_buy_var.get())
        cfg.enable_intermediary_arbitrage = bool(arbitrage_var.get())
        cfg.enable_altruism = bool(altruism_var.get())
        cfg.altruism_gift_fraction = float(altruism_frac_var.get())
        cfg.enable_wealth_redistribution = bool(redist_var.get())
        cfg.redistribution_rate = float(redist_rate_var.get())
        cfg.redistribution_interval_days = max(1, int(redist_int_var.get()))
        cfg.enable_rebellion = bool(rebel_var.get())
        cfg.rebellion_stress_threshold = float(rebel_thresh_var.get())
        cfg.rebellion_seize_fraction = float(rebel_seize_var.get())
        cfg.rebellion_inequality_weight = float(rebel_ineq_w_var.get())

        cfg.central_market = not bool(local_net_var.get())
        cfg.enable_referrals = bool(referrals_var.get())
        cfg.enable_reputation = bool(reputation_var.get())
        cfg.network_topology = topo_var.get()
        cfg.neighbors_contacted_per_hour = max(1, int(k_nbr_var.get()))

        cfg.enable_reconversion = bool(reconv_var.get())
        cfg.reconversion_allow_services = bool(reconv_serv_var.get())
        cfg.reconversion_on_dying_producer = bool(reconv_dying_var.get())
        cfg.reconversion_price_trigger = float(reconv_trig_var.get())
        cfg.reconversion_base_hours = max(1, int(reconv_hrs_var.get()))
        cfg.enable_learning = bool(learn_var.get())
        cfg.learning_mode = learn_mode_var.get()
        cfg.learning_interval_days = max(1, int(learn_int_var.get()))

    def _commit_selected_item_row() -> None:
        if _suppress_item_commit[0]:
            return
        idx = selected_agent_idx[0]
        iid = selected_item_row_id[0]
        cfg = active_config[0]
        if idx is None or iid is None or not (0 <= idx < len(cfg.agents)):
            return
        ag = cfg.agents[idx]
        try:
            ag.initial_inventory[iid] = max(0.0, float(row_init_inv_var.get()))
            ag.consumption_qty[iid] = max(0.0, float(row_cons_qty_var.get()))
            ag.consumption_period_hours[iid] = max(1, int(row_cons_per_var.get()))
            ag.max_deprivation_hours[iid] = SimulationConfig._parse_optional_inf(row_z_var.get(), math.inf)
        except Exception:
            return
        _refresh_agent_item_tree(ag, keep_iid=iid)

    def _commit_selected_agent() -> None:
        idx = selected_agent_idx[0]
        cfg = active_config[0]
        if idx is None or not (0 <= idx < len(cfg.agents)):
            return
        _commit_selected_item_row()
        ag = cfg.agents[idx]
        try:
            ag.name = ag_name_var.get().strip() or ag.name
            ag.strategy = AgentStrategy(ag_strat_var.get())
            p_str = ag_prod_item_var.get()
            if p_str == "Nessuno" or ":" not in p_str:
                ag.produced_item = None
            else:
                ag.produced_item = int(p_str.split(":", 1)[0])
            ag.production_qty = max(0.0, float(ag_prod_qty_var.get()))
            ag.production_interval_hours = max(1, int(ag_prod_int_var.get()))
            ag.production_hour = max(0, int(ag_prod_hour_var.get()))
            ag.hoarding_target_days = max(0.0, float(ag_hoard_days_var.get()))
            ag.markup_aggression = max(0.0, float(ag_markup_var.get()))
            ag.reconversion_sensitivity = max(0.1, float(ag_reconv_sens_var.get()))
            ag.rebellion_propensity = float(max(0.0, min(1.0, float(ag_rebel_prop_var.get()))))
        except Exception:
            return
        _update_agent_tree_row(idx, ag)

    def _build_current_config() -> SimulationConfig:
        _commit_selected_agent()
        cfg = SimulationConfig.from_dict(active_config[0].to_dict())
        _apply_tab1_and_tab2_to_config(cfg)
        return cfg

    # =====================================================================
    # Notebook 3 Schede
    # =====================================================================
    notebook = ttk.Notebook(frm)
    notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

    tab1 = ttk.Frame(notebook, padding=8)
    tab2 = ttk.Frame(notebook, padding=8)
    tab3 = ttk.Frame(notebook, padding=8)
    notebook.add(tab1, text="1. Simulazione & Scenario")
    notebook.add(tab2, text="2. Funzionalita & Fine Tuning (ON/OFF)")
    notebook.add(tab3, text="3. Dettagli Singoli Agenti")

    # ================= PAGINA 1: IMPOSTAZIONI GENERALI =================
    lf_src = ttk.LabelFrame(tab1, text="Caricamento Preset o Nuova Simulazione", padding=8)
    lf_src.pack(fill=tk.X, pady=(0, 6))

    ttk.Label(lf_src, text="Preset esistente / presets/:").grid(row=0, column=0, sticky="w")
    preset_combo = ttk.Combobox(
        lf_src, textvariable=preset_var, values=_refresh_preset_values(), state="readonly", width=32
    )
    preset_combo.grid(row=0, column=1, padx=8, sticky="w")

    def _load_selected_preset(_event: object = None) -> None:
        key = preset_var.get()
        if key in PRESETS:
            cfg = PRESETS[key]()
            _sync_ui_from_config(cfg, f"Scenario attivo: {cfg.name} (preset integrato)")
        elif key in json_preset_map:
            cfg = SimulationConfig.load_json(json_preset_map[key])
            _sync_ui_from_config(cfg, f"Scenario attivo: {cfg.name} ({json_preset_map[key].name})")

    preset_combo.bind("<<ComboboxSelected>>", _load_selected_preset)
    ttk.Button(lf_src, text="Ricarica Preset", command=_load_selected_preset).grid(row=0, column=2, sticky="w")

    ttk.Label(lf_src, textvariable=source_status_var, foreground="#0369a1").grid(
        row=1, column=0, columnspan=3, sticky="w", pady=(4, 4)
    )

    def _load_json_dialog() -> None:
        initial = presets_dir if presets_dir.is_dir() else Path(".")
        path = filedialog.askopenfilename(
            title="Carica configurazione JSON",
            initialdir=str(initial.resolve()),
            filetypes=[("File JSON", "*.json"), ("Tutti i file", "*.*")],
        )
        if not path:
            return
        try:
            cfg = SimulationConfig.load_json(path)
            _sync_ui_from_config(cfg, f"Scenario attivo: {cfg.name} ({Path(path).name})")
        except Exception as exc:
            messagebox.showerror("Errore caricamento JSON", str(exc))

    def _save_json_dialog() -> None:
        try:
            cfg = _build_current_config()
        except Exception as exc:
            messagebox.showerror("Errore configurazione", str(exc))
            return
        presets_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Salva configurazione (Pag.1 + Pag.2 + Pag.3) come JSON",
            initialdir=str(presets_dir.resolve()),
            initialfile=f"{cfg.name}.json",
            defaultextension=".json",
            filetypes=[("File JSON", "*.json")],
        )
        if not path:
            return
        p = Path(path)
        cfg.name = p.stem
        cfg.save_json(p)
        preset_combo["values"] = _refresh_preset_values()
        key = f"[JSON] {p.stem}"
        if key in json_preset_map:
            preset_var.set(key)
        _sync_ui_from_config(cfg, f"Scenario salvato e attivo: {cfg.name} ({p.name})")
        messagebox.showinfo("Preset salvato", f"Configurazione completa salvata in:\n{p.resolve()}")

    def _open_advanced_editor() -> None:
        try:
            cfg = _build_current_config()
        except Exception as exc:
            messagebox.showerror("Errore configurazione", str(exc))
            return

        win = tk.Toplevel(root)
        win.title(f"Editor Completo JSON - {cfg.name}")
        win.geometry("760x620")
        win.transient(root)

        ttk.Label(win, text="JSON completo della simulazione (Pag.1 + Pag.2 + Pag.3):", padding=(10, 8)).pack(anchor="w")
        ed_frame = ttk.Frame(win, padding=(10, 0, 10, 8))
        ed_frame.pack(fill=tk.BOTH, expand=True)
        yscroll = ttk.Scrollbar(ed_frame, orient=tk.VERTICAL)
        txt = tk.Text(ed_frame, wrap="none", font=("Consolas", 9), yscrollcommand=yscroll.set)
        yscroll.config(command=txt.yview)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        txt.insert("1.0", json.dumps(cfg.to_dict(), indent=2))

        def _apply_json(save_to_disk: bool = False) -> None:
            try:
                raw = json.loads(txt.get("1.0", tk.END))
                new_cfg = SimulationConfig.from_dict(raw)
                _sync_ui_from_config(new_cfg, f"Scenario attivo: {new_cfg.name} (modificato in JSON)")
                if save_to_disk:
                    _save_json_dialog()
                win.destroy()
            except Exception as exc:
                messagebox.showerror("JSON non valido", str(exc), parent=win)

        bar = ttk.Frame(win, padding=(10, 0, 10, 10))
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Applica alla Simulazione", command=lambda: _apply_json(False)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Applica e Salva JSON...", command=lambda: _apply_json(True)).pack(side=tk.LEFT)
        ttk.Button(bar, text="Annulla", command=win.destroy).pack(side=tk.RIGHT)

    def _open_items_dialog() -> None:
        _commit_selected_agent()
        cfg = active_config[0]
        win = tk.Toplevel(root)
        win.title("Catalogo Beni & Servizi della Simulazione")
        win.geometry("680x440")
        win.transient(root)

        cols = ("id", "nome", "tipo", "vita", "valore", "essenziale")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=9)
        for c, hd, w in [
            ("id", "ID", 40), ("nome", "Nome", 160), ("tipo", "Tipo", 90),
            ("vita", "Durata (gg/inf)", 110), ("valore", "Valore base", 95), ("essenziale", "Essenziale", 90),
        ]:
            tree.heading(c, text=hd)
            tree.column(c, width=w, anchor="center" if c != "nome" else "w")
        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))

        it_name = tk.StringVar()
        it_type = tk.StringVar(value="good")
        it_life = tk.StringVar(value="inf")
        it_val = tk.DoubleVar(value=1.0)
        it_ess = tk.BooleanVar(value=True)
        sel_it_idx: list[int | None] = [None]

        def _refill() -> None:
            tree.delete(*tree.get_children())
            for i, it in enumerate(cfg.items):
                tree.insert(
                    "", tk.END, iid=str(i),
                    values=(it.item_id, it.name, it.item_type.value, _fmt_inf(it.shelf_life_days) if it.item_type == ItemType.GOOD else "EOD(serv)", f"{it.base_value:g}", "Si" if it.essential else "No"),
                )

        def _on_sel(_e: object = None) -> None:
            s = tree.selection()
            if not s:
                return
            i = int(s[0])
            sel_it_idx[0] = i
            it = cfg.items[i]
            it_name.set(it.name)
            it_type.set(it.item_type.value)
            it_life.set(_fmt_inf(it.shelf_life_days))
            it_val.set(it.base_value)
            it_ess.set(it.essential)

        tree.bind("<<TreeviewSelect>>", _on_sel)

        ed = ttk.Frame(win, padding=(10, 0, 10, 10))
        ed.pack(fill=tk.X)
        ttk.Label(ed, text="Nome:").grid(row=0, column=0, sticky="w")
        ttk.Entry(ed, textvariable=it_name, width=18).grid(row=0, column=1, padx=4)
        ttk.Label(ed, text="Tipo:").grid(row=0, column=2, sticky="w")
        ttk.Combobox(ed, textvariable=it_type, values=["good", "service"], state="readonly", width=9).grid(row=0, column=3, padx=4)
        ttk.Label(ed, text="Durata (gg/inf):").grid(row=0, column=4, sticky="w")
        ttk.Entry(ed, textvariable=it_life, width=8).grid(row=0, column=5, padx=4)
        ttk.Label(ed, text="Valore:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(ed, textvariable=it_val, width=8).grid(row=1, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Checkbutton(ed, text="Essenziale", variable=it_ess).grid(row=1, column=2, columnspan=2, sticky="w", pady=(6, 0))

        def _save_item() -> None:
            if sel_it_idx[0] is None:
                return
            it = cfg.items[sel_it_idx[0]]
            it.name = it_name.get().strip() or it.name
            it.item_type = ItemType(it_type.get())
            it.shelf_life_days = math.inf if it.item_type == ItemType.SERVICE else SimulationConfig._parse_optional_inf(it_life.get(), math.inf)
            it.durability = 0.0 if it.item_type == ItemType.SERVICE else 1.0
            it.base_value = max(0.01, float(it_val.get()))
            it.essential = bool(it_ess.get())
            _refill()
            _sync_ui_from_config(cfg)

        def _add_item() -> None:
            new_id = len(cfg.items)
            tp = ItemType(it_type.get())
            sl = math.inf if tp == ItemType.SERVICE else SimulationConfig._parse_optional_inf(it_life.get(), math.inf)
            new_it = ItemSpec(new_id, it_name.get().strip() or f"Item_{new_id}", tp, shelf_life_days=sl, durability=0.0 if tp == ItemType.SERVICE else 1.0, base_value=max(0.01, float(it_val.get())), essential=bool(it_ess.get()))
            cfg.items.append(new_it)
            for ag in cfg.agents:
                ag.consumption_qty.setdefault(new_id, 1.0)
                ag.consumption_period_hours.setdefault(new_id, 24)
                ag.max_deprivation_hours.setdefault(new_id, 48.0 if new_it.essential else math.inf)
            _refill()
            _sync_ui_from_config(cfg)

        bbar = ttk.Frame(win, padding=(10, 0, 10, 10))
        bbar.pack(fill=tk.X)
        ttk.Button(bbar, text="Aggiorna Selezionato", command=_save_item).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bbar, text="Aggiungi Nuovo Bene/Servizio", command=_add_item).pack(side=tk.LEFT)
        ttk.Button(bbar, text="Chiudi", command=win.destroy).pack(side=tk.RIGHT)
        _refill()
        if cfg.items:
            tree.selection_set("0")
            _on_sel()

    src_btns = ttk.Frame(lf_src)
    src_btns.grid(row=2, column=0, columnspan=3, sticky="w", pady=(2, 2))
    ttk.Button(src_btns, text="Carica JSON...", command=_load_json_dialog).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(src_btns, text="Salva Preset JSON...", command=_save_json_dialog).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(src_btns, text="Configura Beni/Servizi...", command=_open_items_dialog).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(src_btns, text="Editor JSON Completo...", command=_open_advanced_editor).pack(side=tk.LEFT)

    # Box Nuova Simulazione (crea struttura generale da zero, poi i singoli agenti si regolano in Pagina 3)
    lf_new = ttk.LabelFrame(tab1, text="Crea Nuova Simulazione da Zero (poi personalizza i singoli agenti in Scheda 3)", padding=8)
    lf_new.pack(fill=tk.X, pady=(0, 6))
    ttk.Label(lf_new, text="Agenti iniziali:").grid(row=0, column=0, sticky="w")
    ttk.Entry(lf_new, textvariable=new_agents_var, width=6).grid(row=0, column=1, padx=(4, 12))
    ttk.Label(lf_new, text="Beni:").grid(row=0, column=2, sticky="w")
    ttk.Entry(lf_new, textvariable=new_goods_var, width=5).grid(row=0, column=3, padx=(4, 12))
    ttk.Label(lf_new, text="Servizi:").grid(row=0, column=4, sticky="w")
    ttk.Entry(lf_new, textvariable=new_services_var, width=5).grid(row=0, column=5, padx=(4, 12))
    ttk.Label(lf_new, text="Durata beni (gg/inf):").grid(row=0, column=6, sticky="w")
    ttk.Entry(lf_new, textvariable=new_shelf_var, width=6).grid(row=0, column=7, padx=(4, 12))

    def _create_new_simulation() -> None:
        try:
            new_cfg = build_parametric_scenario(
                num_agents=max(1, int(new_agents_var.get())),
                num_goods=max(0, int(new_goods_var.get())),
                num_services=max(0, int(new_services_var.get())),
                good_shelf_life_days=SimulationConfig._parse_optional_inf(new_shelf_var.get(), math.inf),
                num_days=max(1, int(days_var.get())),
                seed=int(seed_var.get()),
            )
            if not new_cfg.items:
                raise ValueError("Inserisci almeno 1 bene o 1 servizio.")
            _apply_tab1_and_tab2_to_config(new_cfg)
            new_cfg.name = f"nuova_{len(new_cfg.agents)}ag_{len(new_cfg.items)}item"
            _sync_ui_from_config(new_cfg, f"Nuova simulazione creata: {new_cfg.name} (modifica agenti in Scheda 3)")
            notebook.select(tab3)
        except Exception as exc:
            messagebox.showerror("Errore creazione", str(exc))

    ttk.Button(lf_new, text="Crea Nuova Simulazione", command=_create_new_simulation).grid(row=0, column=8, sticky="e")

    # Parametri Generali Simulazione (solo parametri globali, nessun dato del singolo agente!)
    lf_gen = ttk.LabelFrame(tab1, text="Parametri Generali della Simulazione", padding=8)
    lf_gen.pack(fill=tk.X)

    ttk.Label(lf_gen, text="Nome scenario:").grid(row=0, column=0, sticky="w", pady=2)
    ttk.Entry(lf_gen, textvariable=sim_name_var, width=22).grid(row=0, column=1, sticky="w", padx=(6, 18))
    ttk.Label(lf_gen, text="Cartella output (opz.):").grid(row=0, column=2, sticky="w", pady=2)
    ttk.Entry(lf_gen, textvariable=run_folder_var, width=22).grid(row=0, column=3, sticky="w", padx=6)

    ttk.Label(lf_gen, text="Giorni simulazione:").grid(row=1, column=0, sticky="w", pady=2)
    ttk.Entry(lf_gen, textvariable=days_var, width=10).grid(row=1, column=1, sticky="w", padx=(6, 18))
    ttk.Label(lf_gen, text="Ore per giorno:").grid(row=1, column=2, sticky="w", pady=2)
    ttk.Entry(lf_gen, textvariable=hours_day_var, width=10).grid(row=1, column=3, sticky="w", padx=6)

    ttk.Label(lf_gen, text="Seed casuale:").grid(row=2, column=0, sticky="w", pady=2)
    ttk.Entry(lf_gen, textvariable=seed_var, width=10).grid(row=2, column=1, sticky="w", padx=(6, 18))
    ttk.Label(lf_gen, text="Orario produzione:").grid(row=2, column=2, sticky="w", pady=2)
    ttk.Combobox(
        lf_gen, textvariable=prod_sched_var, values=["start_of_day", "hourly_distributed", "at_agent_hour"],
        state="readonly", width=18,
    ).grid(row=2, column=3, sticky="w", padx=6)

    ttk.Label(lf_gen, text="Modalita consumo:").grid(row=3, column=0, sticky="w", pady=2)
    ttk.Combobox(
        lf_gen, textvariable=cons_mode_var, values=["eod_only", "continuous_and_eod"], state="readonly", width=18
    ).grid(row=3, column=1, sticky="w", padx=(6, 18))

    ttk.Checkbutton(lf_gen, text="Esporta bundle MATLAB (.m + CSV)", variable=matlab_var).grid(
        row=4, column=0, columnspan=2, sticky="w", pady=(6, 2)
    )
    ttk.Checkbutton(lf_gen, text="Apri automaticamente dashboard HTML", variable=open_dash_var).grid(
        row=4, column=2, columnspan=2, sticky="w", pady=(6, 2)
    )

    # ================= PAGINA 2: FINE TUNING FUNZIONALITA ON/OFF =================
    def _set_all_capabilities(enabled: bool) -> None:
        for v in (
            resell_goods_var, serv_prod_only_var, serv_expire_var, serv_eod_disc_var,
            good_decay_var, comm_money_var, bid_esc_var, bid_relax_var,
            ask_adapt_var, depr_death_var, norm_z_var, predation_var,
            withhold_var, hoard_buy_var, arbitrage_var, altruism_var,
            redist_var, rebel_var, local_net_var, referrals_var, reputation_var,
            reconv_var, reconv_serv_var, reconv_dying_var, learn_var,
        ):
            v.set(enabled)
        bid_ess_only_var.set(False)
        if not enabled:
            fractional_var.set(False)
            x0_var.set(0.0)
        elif x0_var.get() <= 0.0:
            x0_var.set(0.05)

    top2 = ttk.Frame(tab2)
    top2.pack(fill=tk.X, pady=(0, 6))
    ttk.Button(top2, text="Attiva Tutte", command=lambda: _set_all_capabilities(True)).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(top2, text="Disattiva Tutte (Solo Baratto Base)", command=lambda: _set_all_capabilities(False)).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(top2, text="Ripristina da Preset", command=_load_selected_preset).pack(side=tk.LEFT)

    grid2 = ttk.Frame(tab2)
    grid2.pack(fill=tk.X)

    b1 = ttk.LabelFrame(grid2, text="1. Beni/Servizi & Moneta-Merce", padding=5)
    b1.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=(0, 5))
    ttk.Checkbutton(b1, text="Beni rivendibili da chiunque", variable=resell_goods_var).grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Servizi solo dal produttore", variable=serv_prod_only_var).grid(row=1, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Servizi: reset capacita mezzanotte", variable=serv_expire_var).grid(row=2, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Crollo prezzo servizi fine giornata", variable=serv_eod_disc_var).grid(row=3, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Deperimento beni (shelf_life/dur)", variable=good_decay_var).grid(row=4, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Quantita frazionarie negli scambi", variable=fractional_var).grid(row=5, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b1, text="Moneta-merce endogena (sens.):", variable=comm_money_var).grid(row=6, column=0, sticky="w")
    ttk.Entry(b1, textvariable=comm_sens_var, width=5).grid(row=6, column=1, sticky="e", padx=2)

    b2 = ttk.LabelFrame(grid2, text="2. Offerte, Demotivazione & Morte", padding=5)
    b2.grid(row=0, column=1, sticky="nsew", padx=(0, 5), pady=(0, 5))
    ttk.Checkbutton(b2, text="Aumento offerte y(1+x) se mancante", variable=bid_esc_var).grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b2, text="Aumenta offerte solo essenziali", variable=bid_ess_only_var).grid(row=1, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b2, text="Demotivazione/rilasso offerte sazio", variable=bid_relax_var).grid(row=2, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b2, text="Adatta ask venditori ai prezzi", variable=ask_adapt_var).grid(row=3, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b2, text="Morte per privazione dopo z ore", variable=depr_death_var).grid(row=4, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b2, text="Normalizza urgenza su z", variable=norm_z_var).grid(row=5, column=0, columnspan=2, sticky="w")
    f2a = ttk.Frame(b2)
    f2a.grid(row=6, column=0, columnspan=2, sticky="w")
    ttk.Combobox(f2a, textvariable=urg_var, values=["hyperbolic", "constant"], state="readonly", width=9).pack(side=tk.LEFT, padx=(0, 3))
    ttk.Label(f2a, text="x0").pack(side=tk.LEFT)
    ttk.Entry(f2a, textvariable=x0_var, width=5).pack(side=tk.LEFT, padx=(2, 3))
    ttk.Label(f2a, text="a").pack(side=tk.LEFT)
    ttk.Entry(f2a, textvariable=alpha_var, width=4).pack(side=tk.LEFT, padx=(2, 0))

    b3 = ttk.LabelFrame(grid2, text="3. Accaparram., Aiuto, Ridistrib. & Ribellione", padding=5)
    b3.grid(row=0, column=2, sticky="nsew", pady=(0, 5))
    ttk.Checkbutton(b3, text="Predazione scarsita (crisi)", variable=predation_var).grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b3, text="Hoarder trattengono in pace", variable=withhold_var).grid(row=1, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b3, text="Acquisti extra accaparramento", variable=hoard_buy_var).grid(row=2, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b3, text="Arbitraggio Intermediari", variable=arbitrage_var).grid(row=3, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b3, text="Aiuto in crisi (quota):", variable=altruism_var).grid(row=4, column=0, sticky="w")
    ttk.Entry(b3, textvariable=altruism_frac_var, width=5).grid(row=4, column=1, sticky="e", padx=2)
    ttk.Checkbutton(b3, text="Ridistrib. (tasso/gg):", variable=redist_var).grid(row=5, column=0, sticky="w")
    f3r = ttk.Frame(b3)
    f3r.grid(row=5, column=1, sticky="e")
    ttk.Entry(f3r, textvariable=redist_rate_var, width=4).pack(side=tk.LEFT, padx=(0, 2))
    ttk.Entry(f3r, textvariable=redist_int_var, width=3).pack(side=tk.LEFT)
    ttk.Checkbutton(b3, text="Ribellione (sogl/espr/dis):", variable=rebel_var).grid(row=6, column=0, sticky="w")
    f3b = ttk.Frame(b3)
    f3b.grid(row=6, column=1, sticky="e")
    ttk.Entry(f3b, textvariable=rebel_thresh_var, width=4).pack(side=tk.LEFT, padx=(0, 2))
    ttk.Entry(f3b, textvariable=rebel_seize_var, width=4).pack(side=tk.LEFT, padx=(0, 2))
    ttk.Entry(f3b, textvariable=rebel_ineq_w_var, width=4).pack(side=tk.LEFT)

    b4 = ttk.LabelFrame(grid2, text="4. Rete Sociale, Info & Reputazione", padding=5)
    b4.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
    ttk.Checkbutton(b4, text="Rete sociale locale (off=centrale)", variable=local_net_var).grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b4, text="Passaparola ('chi ha bene?')", variable=referrals_var).grid(row=1, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(b4, text="Reputazione e boicottaggio", variable=reputation_var).grid(row=2, column=0, columnspan=2, sticky="w")
    ttk.Label(b4, text="Topologia:").grid(row=3, column=0, sticky="w")
    ttk.Combobox(
        b4, textvariable=topo_var, values=["watts_strogatz", "erdos_renyi", "barabasi_albert", "ring", "complete"],
        state="readonly", width=13,
    ).grid(row=3, column=1, sticky="e", padx=2)
    ttk.Label(b4, text="Vicini/ora (k):").grid(row=4, column=0, sticky="w")
    ttk.Entry(b4, textvariable=k_nbr_var, width=5).grid(row=4, column=1, sticky="e", padx=2)

    b5 = ttk.LabelFrame(grid2, text="5. Riconversione & Apprendimento", padding=5)
    b5.grid(row=1, column=1, columnspan=2, sticky="nsew")
    ttk.Checkbutton(b5, text="Riconversione produttiva (cambia bene)", variable=reconv_var).grid(row=0, column=0, sticky="w")
    ttk.Checkbutton(b5, text="Consenti riconversione verso servizi", variable=reconv_serv_var).grid(row=0, column=1, sticky="w", padx=(10, 0))
    ttk.Checkbutton(b5, text="Anticipa se produttore vicino muore", variable=reconv_dying_var).grid(row=1, column=0, sticky="w")
    f5r = ttk.Frame(b5)
    f5r.grid(row=1, column=1, sticky="w", padx=(10, 0))
    ttk.Label(f5r, text="Trig / Ore:").pack(side=tk.LEFT)
    ttk.Entry(f5r, textvariable=reconv_trig_var, width=4).pack(side=tk.LEFT, padx=(3, 3))
    ttk.Entry(f5r, textvariable=reconv_hrs_var, width=4).pack(side=tk.LEFT)
    ttk.Checkbutton(b5, text="Apprendimento strategie", variable=learn_var).grid(row=2, column=0, sticky="w", pady=(4, 0))
    f5l = ttk.Frame(b5)
    f5l.grid(row=2, column=1, sticky="w", padx=(10, 0), pady=(4, 0))
    ttk.Combobox(f5l, textvariable=learn_mode_var, values=["evolutionary", "rl"], state="readonly", width=11).pack(side=tk.LEFT, padx=(0, 3))
    ttk.Label(f5l, text="gg:").pack(side=tk.LEFT)
    ttk.Entry(f5l, textvariable=learn_int_var, width=3).pack(side=tk.LEFT, padx=(2, 0))

    grid2.columnconfigure(0, weight=1)
    grid2.columnconfigure(1, weight=1)
    grid2.columnconfigure(2, weight=1)

    # ================= PAGINA 3: DETTAGLI SINGOLI AGENTI =================
    p3_left = ttk.Frame(tab3)
    p3_left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
    p3_right = ttk.Frame(tab3)
    p3_right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    ttk.Label(p3_left, text="Elenco Agenti (seleziona per modificare):", font=("Segoe UI", 9, "bold")).pack(anchor="w")

    ag_tree_frame = ttk.Frame(p3_left)
    ag_tree_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 4))
    ag_scroll = ttk.Scrollbar(ag_tree_frame, orient=tk.VERTICAL)
    ag_tree = ttk.Treeview(
        ag_tree_frame,
        columns=("nome", "strat", "prod"),
        show="headings",
        height=13,
        yscrollcommand=ag_scroll.set,
    )
    ag_scroll.config(command=ag_tree.yview)
    ag_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    ag_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    ag_tree.heading("nome", text="Agente")
    ag_tree.heading("strat", text="Strategia")
    ag_tree.heading("prod", text="Produce")
    ag_tree.column("nome", width=115)
    ag_tree.column("strat", width=78)
    ag_tree.column("prod", width=95)

    def _prod_summary(ag: AgentSpec) -> str:
        if ag.produced_item is None or ag.produced_item >= len(active_config[0].items):
            return "Nulla (0)"
        nm = active_config[0].items[ag.produced_item].name[:8]
        return f"{nm} ({ag.production_qty:g})"

    def _update_agent_tree_row(idx: int, ag: AgentSpec) -> None:
        iid = str(idx)
        if ag_tree.exists(iid):
            ag_tree.item(iid, values=(ag.name, ag.strategy.value, _prod_summary(ag)))

    def _refresh_agent_item_tree(ag: AgentSpec, keep_iid: int | None = None) -> None:
        item_tree.delete(*item_tree.get_children())
        for it in active_config[0].items:
            k = it.item_id
            inv_v = ag.initial_inventory.get(k, 0.0)
            req_v = ag.consumption_qty.get(k, 0.0)
            per_v = ag.consumption_period_hours.get(k, 24)
            z_v = ag.max_deprivation_hours.get(k, math.inf)
            item_tree.insert(
                "", tk.END, iid=str(k),
                values=(
                    f"{k}: {it.name}",
                    "Servizio" if it.item_type == ItemType.SERVICE else "Bene",
                    f"{inv_v:g}",
                    f"{req_v:g}",
                    str(per_v),
                    _fmt_inf(z_v),
                ),
            )
        if keep_iid is not None and item_tree.exists(str(keep_iid)):
            item_tree.selection_set(str(keep_iid))
        elif active_config[0].items:
            first_k = str(active_config[0].items[0].item_id)
            item_tree.selection_set(first_k)
            _on_item_row_select()

    def _load_agent_into_editor(idx: int) -> None:
        cfg = active_config[0]
        if not (0 <= idx < len(cfg.agents)):
            return
        selected_agent_idx[0] = idx
        ag = cfg.agents[idx]
        ag_name_var.set(ag.name)
        ag_strat_var.set(ag.strategy.value)
        choices = _item_choice_labels(cfg)
        ag_prod_combo["values"] = choices
        if ag.produced_item is not None and 0 <= ag.produced_item < len(cfg.items):
            ag_prod_item_var.set(choices[ag.produced_item + 1])
        else:
            ag_prod_item_var.set("Nessuno")
        ag_prod_qty_var.set(ag.production_qty)
        ag_prod_int_var.set(ag.production_interval_hours)
        ag_prod_hour_var.set(ag.production_hour)
        ag_hoard_days_var.set(ag.hoarding_target_days)
        ag_markup_var.set(ag.markup_aggression)
        ag_reconv_sens_var.set(ag.reconversion_sensitivity)
        ag_rebel_prop_var.set(ag.rebellion_propensity)
        selected_item_row_id[0] = None
        _refresh_agent_item_tree(ag)

    def _refresh_agent_list(select_idx: int | None = None) -> None:
        selected_agent_idx[0] = None
        ag_tree.delete(*ag_tree.get_children())
        for idx, ag in enumerate(active_config[0].agents):
            ag_tree.insert("", tk.END, iid=str(idx), values=(ag.name, ag.strategy.value, _prod_summary(ag)))
        if select_idx is not None and 0 <= select_idx < len(active_config[0].agents):
            ag_tree.selection_set(str(select_idx))
            _load_agent_into_editor(select_idx)

    def _on_agent_select(_event: object = None) -> None:
        sel = ag_tree.selection()
        if not sel:
            return
        new_idx = int(sel[0])
        if selected_agent_idx[0] is not None and selected_agent_idx[0] != new_idx:
            _commit_selected_agent()
        _load_agent_into_editor(new_idx)

    ag_tree.bind("<<TreeviewSelect>>", _on_agent_select)

    def _add_agent(clone: bool = False) -> None:
        _commit_selected_agent()
        cfg = active_config[0]
        new_id = len(cfg.agents)
        if clone and selected_agent_idx[0] is not None and 0 <= selected_agent_idx[0] < len(cfg.agents):
            src = cfg.agents[selected_agent_idx[0]]
            new_ag = AgentSpec(
                agent_id=new_id,
                name=f"{src.name}_copia",
                produced_item=src.produced_item,
                production_qty=src.production_qty,
                production_interval_hours=src.production_interval_hours,
                production_hour=src.production_hour,
                strategy=src.strategy,
                initial_inventory=dict(src.initial_inventory),
                consumption_qty=dict(src.consumption_qty),
                consumption_period_hours=dict(src.consumption_period_hours),
                max_deprivation_hours=dict(src.max_deprivation_hours),
                hoarding_target_days=src.hoarding_target_days,
                markup_aggression=src.markup_aggression,
                reconversion_sensitivity=src.reconversion_sensitivity,
                rebellion_propensity=src.rebellion_propensity,
            )
        else:
            p_item = (new_id % len(cfg.items)) if cfg.items else None
            new_ag = AgentSpec(
                agent_id=new_id,
                name=f"Agente_{new_id + 1}",
                produced_item=p_item,
                production_qty=4.0,
                consumption_qty={it.item_id: 1.0 for it in cfg.items},
                consumption_period_hours={it.item_id: 24 for it in cfg.items},
                max_deprivation_hours={it.item_id: (48.0 if it.essential else math.inf) for it in cfg.items},
            )
        cfg.agents.append(new_ag)
        _refresh_agent_list(select_idx=new_id)

    def _remove_agent() -> None:
        cfg = active_config[0]
        if len(cfg.agents) <= 1:
            messagebox.showwarning("Operazione non consentita", "Deve rimanere almeno un agente nella simulazione.")
            return
        idx = selected_agent_idx[0]
        if idx is None or not (0 <= idx < len(cfg.agents)):
            return
        cfg.agents.pop(idx)
        for new_i, ag in enumerate(cfg.agents):
            ag.agent_id = new_i
        _refresh_agent_list(select_idx=min(idx, len(cfg.agents) - 1))

    ag_btn_bar = ttk.Frame(p3_left)
    ag_btn_bar.pack(fill=tk.X)
    ttk.Button(ag_btn_bar, text="+ Aggiungi", command=lambda: _add_agent(False)).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(ag_btn_bar, text="Duplica", command=lambda: _add_agent(True)).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(ag_btn_bar, text="- Rimuovi", command=_remove_agent).pack(side=tk.LEFT)

    # Pannello Destro Pagina 3: dettagli agente + consumi/scorte/z per ogni bene
    lf_ag = ttk.LabelFrame(p3_right, text="Parametri Agente Selezionato", padding=6)
    lf_ag.pack(fill=tk.X, pady=(0, 6))

    ttk.Label(lf_ag, text="Nome:").grid(row=0, column=0, sticky="w", pady=2)
    ttk.Entry(lf_ag, textvariable=ag_name_var, width=18).grid(row=0, column=1, sticky="w", padx=(4, 12))
    ttk.Label(lf_ag, text="Strategia:").grid(row=0, column=2, sticky="w", pady=2)
    ttk.Combobox(lf_ag, textvariable=ag_strat_var, values=["producer", "hoarder", "intermediary"], state="readonly", width=13).grid(row=0, column=3, sticky="w", padx=4)

    ttk.Label(lf_ag, text="Produce:").grid(row=1, column=0, sticky="w", pady=2)
    ag_prod_combo = ttk.Combobox(lf_ag, textvariable=ag_prod_item_var, values=[], state="readonly", width=18)
    ag_prod_combo.grid(row=1, column=1, sticky="w", padx=(4, 12))
    ttk.Label(lf_ag, text="Qta prodotta:").grid(row=1, column=2, sticky="w", pady=2)
    ttk.Entry(lf_ag, textvariable=ag_prod_qty_var, width=8).grid(row=1, column=3, sticky="w", padx=4)

    ttk.Label(lf_ag, text="Intervallo/Ora prod.:").grid(row=2, column=0, sticky="w", pady=2)
    f_pi = ttk.Frame(lf_ag)
    f_pi.grid(row=2, column=1, sticky="w", padx=(4, 12))
    ttk.Entry(f_pi, textvariable=ag_prod_int_var, width=5).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(f_pi, textvariable=ag_prod_hour_var, width=4).pack(side=tk.LEFT)
    ttk.Label(lf_ag, text="Hoard gg / Markup:").grid(row=2, column=2, sticky="w", pady=2)
    f_hm = ttk.Frame(lf_ag)
    f_hm.grid(row=2, column=3, sticky="w", padx=4)
    ttk.Entry(f_hm, textvariable=ag_hoard_days_var, width=5).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(f_hm, textvariable=ag_markup_var, width=5).pack(side=tk.LEFT)

    ttk.Label(lf_ag, text="Sensib. riconv. / Prop. ribellione:").grid(row=3, column=0, sticky="w", pady=2)
    f_sr = ttk.Frame(lf_ag)
    f_sr.grid(row=3, column=1, sticky="w", padx=(4, 12))
    ttk.Entry(f_sr, textvariable=ag_reconv_sens_var, width=6).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(f_sr, textvariable=ag_rebel_prop_var, width=6).pack(side=tk.LEFT)
    ttk.Button(lf_ag, text="Applica Parametri Agente", command=_commit_selected_agent).grid(
        row=3, column=2, columnspan=2, sticky="e", padx=4
    )

    lf_items = ttk.LabelFrame(p3_right, text="Scorte Iniziali, Fabbisogno, Periodo e z per ciascun Bene/Servizio", padding=6)
    lf_items.pack(fill=tk.BOTH, expand=True)

    item_tree = ttk.Treeview(
        lf_items,
        columns=("item", "tipo", "scorta", "fabb", "periodo", "z"),
        show="headings",
        height=6,
    )
    for c, hd, w in [
        ("item", "Bene/Servizio", 125), ("tipo", "Tipo", 62), ("scorta", "Scorta Init", 68),
        ("fabb", "Fabbisogno", 72), ("periodo", "Periodo(h)", 68), ("z", "z max(h)", 68),
    ]:
        item_tree.heading(c, text=hd)
        item_tree.column(c, width=w, anchor="center" if c != "item" else "w")
    item_tree.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

    def _on_item_row_select(_event: object = None) -> None:
        sel = item_tree.selection()
        if not sel:
            return
        iid = int(sel[0])
        if selected_item_row_id[0] is not None and selected_item_row_id[0] != iid:
            _commit_selected_item_row()
        idx = selected_agent_idx[0]
        if idx is None or not (0 <= idx < len(active_config[0].agents)):
            return
        ag = active_config[0].agents[idx]
        selected_item_row_id[0] = iid
        _suppress_item_commit[0] = True
        try:
            it_nm = active_config[0].items[iid].name if iid < len(active_config[0].items) else str(iid)
            row_item_label_var.set(f"{iid}: {it_nm}")
            row_init_inv_var.set(ag.initial_inventory.get(iid, 0.0))
            row_cons_qty_var.set(ag.consumption_qty.get(iid, 0.0))
            row_cons_per_var.set(ag.consumption_period_hours.get(iid, 24))
            row_z_var.set(_fmt_inf(ag.max_deprivation_hours.get(iid, math.inf)))
        finally:
            _suppress_item_commit[0] = False

    item_tree.bind("<<TreeviewSelect>>", _on_item_row_select)

    row_ed = ttk.Frame(lf_items)
    row_ed.pack(fill=tk.X)
    ttk.Label(row_ed, textvariable=row_item_label_var, font=("Segoe UI", 9, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 3))
    ttk.Label(row_ed, text="Scorta init:").grid(row=1, column=0, sticky="w")
    ttk.Entry(row_ed, textvariable=row_init_inv_var, width=7).grid(row=1, column=1, sticky="w", padx=(3, 10))
    ttk.Label(row_ed, text="Fabbisogno:").grid(row=1, column=2, sticky="w")
    ttk.Entry(row_ed, textvariable=row_cons_qty_var, width=7).grid(row=1, column=3, sticky="w", padx=(3, 10))
    ttk.Label(row_ed, text="Periodo (h):").grid(row=2, column=0, sticky="w", pady=(3, 0))
    ttk.Entry(row_ed, textvariable=row_cons_per_var, width=7).grid(row=2, column=1, sticky="w", padx=(3, 10), pady=(3, 0))
    ttk.Label(row_ed, text="z max (h/inf):").grid(row=2, column=2, sticky="w", pady=(3, 0))
    ttk.Entry(row_ed, textvariable=row_z_var, width=7).grid(row=2, column=3, sticky="w", padx=(3, 10), pady=(3, 0))
    ttk.Button(row_ed, text="Salva Riga Item", command=_commit_selected_item_row).grid(row=1, column=4, rowspan=2, sticky="e")

    # ================= PULSANTI & LOG IN BASSO =================
    btn_bar = ttk.Frame(frm)
    btn_bar.pack(fill=tk.X, pady=(2, 6))

    lf_log = ttk.LabelFrame(frm, text="Riepilogo Risultati Ultima Simulazione", padding=6)
    lf_log.pack(fill=tk.BOTH, expand=True)

    log_scroll = ttk.Scrollbar(lf_log, orient=tk.VERTICAL)
    log_box = tk.Text(lf_log, height=6, wrap="word", font=("Consolas", 9), yscrollcommand=log_scroll.set)
    log_scroll.config(command=log_box.yview)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    log_box.insert(
        tk.END,
        "Qui apparira il riepilogo numerico della simulazione al termine dell'esecuzione\n"
        "(agenti sopravvissuti, scambi, aiuti, ricchezza ridistribuita, Gini, eventuale\n"
        "moneta-merce emergente e percorso dei grafici e dei file esportati).\n",
    )

    def _open_output() -> None:
        target = last_out_dir[0] or Path(default_output_root)
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target.resolve()))

    def _run() -> None:
        try:
            cfg = _build_current_config()
            folder = run_folder_var.get().strip() or cfg.name
            out_dir = Path(default_output_root) / folder
            last_out_dir[0] = out_dir

            log_box.delete("1.0", tk.END)
            log_box.insert(tk.END, f"Esecuzione in corso di '{cfg.name}' ({cfg.num_days} giorni, {len(cfg.agents)} agenti)...\n")
            root.update_idletasks()

            engine = SimulationEngine(cfg)
            history = engine.run()
            summary = summarize_history(history)
            generate_all_plots(history, cfg, out_dir)
            export_csv_json(history, cfg, out_dir)
            if matlab_var.get():
                export_matlab_bundle(history, cfg, out_dir)

            log_box.delete("1.0", tk.END)
            log_box.insert(tk.END, f"Completato: {cfg.name}\nOutput in: {out_dir.resolve()}\n\n")
            for k, v in summary.items():
                log_box.insert(tk.END, f"  - {k}: {v}\n")

            if open_dash_var.get():
                webbrowser.open((out_dir / "dashboard.html").resolve().as_uri())
        except Exception as exc:
            messagebox.showerror("Errore simulazione", str(exc))

    ttk.Button(btn_bar, text="Avvia Simulazione & Genera Grafici", command=_run).pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
    )
    ttk.Button(btn_bar, text="Apri Cartella Output", command=_open_output).pack(side=tk.RIGHT)

    _load_selected_preset()
    root.update_idletasks()
    req_w = max(950, root.winfo_reqwidth() + 20)
    req_h = max(760, root.winfo_reqheight() + 20)
    root.geometry(f"{req_w}x{req_h}")
    root.minsize(req_w, req_h)

    if _blocking:
        root.mainloop()
    return root
