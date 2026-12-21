# Simulatore Economico Agent-Based (Beni vs Servizi, Urgenza Biologica, Istituzioni e Ribellione)

Simulatore economico multi-agente completamente parametrico, progettato per scalare dal **caso base stazionario `1 1 1 1`** (4 agenti, 2 beni + 2 servizi, baratto 1:1) fino a economie su larga scala (`N = 1000` agenti) con reti sociali decentralizzate, urgenza biologica non lineare, moneta-merce endogena, riconversione produttiva, apprendimento evolutivo/RL, altruismo, redistribuzione fiscale e ribellione sociale.

- **Beni (materiali)**: accumulabili, rivendibili da chiunque, con durata di deperimento variabile in giorni (`shelf_life_days` = `1, 2, 3, 4, 100...` gestita a lotti FIFO, oppure `inf` = non deperibile).
- **Servizi (immateriali)**: offerti dalle persone fino a una capacità massima giornaliera; non sono accumulabili nei giorni successivi né da chi li offre né da chi li riceve (il reset a mezzanotte modella il limite giornaliero di erogazione).

---

## Struttura Modulare del Progetto

- `sim_econ/`
  - `models.py` — Strutture dati (`ItemType`, `ItemSpec`, `AgentSpec`, `AgentState`, `AgentStrategy`, `TradeRecord`, `SimulationHistory`).
  - `config.py` — `SimulationConfig`: tutti i parametri del modello e toggle individuali con salvataggio/caricamento JSON.
  - `presets.py` — Scenari pronti (`stationary_1111`, `biological_panic`, `endogenous_money`, `cascade_reconversion`, `cascade_collapse`, `complex_full`) e generatore parametrico `build_parametric_scenario(...)`.
  - `network.py` — Topologie di rete locale (`complete`, `watts_strogatz`, `erdos_renyi`, `barabasi_albert`, `ring`), liste di adiacenza $O(\deg)$, passaparola (`ask_referrals`) e memoria reputazionale / boicottaggio.
  - `pricing.py` — Asimmetria ontologica beni/servizi, scadenza potere contrattuale dei servizi a fine giornata, urgenza biologica $x_{i,k}(t) = x_0 \cdot (1 / (z_{i,k} - \Delta t_{i,k}))^\alpha$, predazione da scarsità, moneta-merce endogena e baratto a rapporti variabili.
  - `reconversion.py` — Rilevazione fragilità su grafo di dipendenze e riconversione produttiva con guardia anti-stampede.
  - `learning.py` — Apprendimento evolutivo / RL (`PRODUCER`, `HOARDER`, `INTERMEDIARY`).
  - `engine.py` — Motore orario/giornaliero `SimulationEngine` (altruismo, redistribuzione fiscale, stress e ribellione endogena).
  - `metrics.py` — Gini della ricchezza, tasso di sopravvivenza, indice di moneta-merce emergente.
  - `plotting/`
    - `png_charts.py` — Grafici PNG ad alta risoluzione basati su Pillow.
    - `html_dashboard.py` — Dashboard HTML5 interattiva autonoma (`dashboard.html`).
    - `mpl_charts.py` — Backend Matplotlib opzionale (se installato).
  - `exporters/`
    - `csv_json.py` — Esportazione completa `config.json`, `summary.json`, `macro_timeseries.csv`, `items_timeseries.csv`, `trades.csv`.
    - `matlab_exporter.py` — Bundle MATLAB: matrici CSV, `load_and_plot_sim.m` e `run_abm_model.m`.
  - `gui.py` — Interfaccia grafica Tkinter a 3 schede (Parametri Generali, Toggle Funzionalità, Editor Individuale Agenti).
- `run_simulation.py` — Entry point CLI e GUI.
- `run_paper_experiments.py` — Suite parallela da **435 simulazioni** (`Study 1..4`, `N=14..1000`) con test statistici (Mann-Whitney U, Welch *t*-test), tabelle Markdown/LaTeX e figure ad alta definizione (300 DPI PNG/PDF + SVG).
- `outputs/journal_study/` — Dataset completo (`all_runs_raw.csv`, `summary_stats.csv`), tabelle (`paper_tables.md`, `paper_tables.tex`), figure `fig1..fig4` e script MATLAB (`matlab/plot_journal_results.m`).
- `tests/test_simulation.py` — Suite di test automatici.
- `Guida_Completa_Simulatore_e_Dashboard.docx` — Documentazione completa del modello, della GUI e dei risultati sperimentali.

---

## Installazione e Requisiti

```bash
pip install -r requirements.txt
```

Dipendenze principali fissate in `requirements.txt`: `numpy==2.2.6`, `scipy==1.14.1`, `Pillow==11.1.0`.

---

## Esecuzione Rapida & Riproducibilità Paper

```bash
# Caso stazionario 1 1 1 1
python run_simulation.py --preset stationary_1111

# Scenario complesso completo (rete locale, urgenza iperbolica, moneta-merce, riconversione, learning)
python run_simulation.py --preset complex_full --days 40

# Esegui tutti i preset
python run_simulation.py --all-presets

# Scenario custom completamente parametrico da riga di comando (con durata beni 3 giorni)
python run_simulation.py --custom --agents 20 --goods 4 --services 3 --prod-qty 12 --req-qty 1 --z-hours 60 --good-shelf-life 3 --days 30

# Avvia interfaccia grafica Tkinter (3 schede)
python run_simulation.py --gui

# Rigenera tabelle e figure HD dai CSV della campagna sperimentale
python run_paper_experiments.py --rebuild-from-csv

# Riesegui da zero tutte le 435 simulazioni del paper
python run_paper_experiments.py

# Suite test automatici
python -m unittest discover -s tests -v
```

---

## Grafici Generati

Per ogni esecuzione in `outputs/<nome_scenario>/`:
- `dashboard.html`: dashboard interattiva nel browser (filtri Beni/Servizi, selezione serie, scala logaritmica, tooltip orari, rete sociale, tabella scambi/eventi).
- `plots/01_beni_servizi_disponibili.png`: disponibilita totale nel tempo (linea continua = beni, tratteggiata = servizi).
- `plots/02_beni_accumulati.png`: surplus accumulato (riserva di valore oltre il fabbisogno).
- `plots/03_livello_desiderio.png`: desiderio medio e picco di panico d'acquisto.
- `plots/04_prezzi_e_moneta_merce.png`: indice dei prezzi relativi e punteggio di moneta-merce endogena.
- `plots/05_dinamica_macro_sociale.png`: sopravvissuti, produttori attivi per item, Gini e scambi/ora.
- `plots/06_ricchezza_agenti.png`: andamento ricchezza individuale degli agenti.
- `plots/07_heatmap_e_rete.png`: heatmap desiderio per agente/tempo e grafo finale rete sociale & fiducia.

---

## Esportatore MATLAB (`outputs/<nome_scenario>/matlab/`)

L'esportazione MATLAB genera due script pronti all'uso piu tutte le matrici CSV in `matlab/sim_data/`:
1. `load_and_plot_sim.m`: importa tutti i risultati della simulazione Python in una `struct` MATLAB e crea grafici multi-pannello e heatmap di fiducia.
2. `run_abm_model.m`: modello ABM parametrico standalone in MATLAB inizializzato con i parametri correnti (per eseguire sweep parametrici o analisi direttamente in MATLAB/Octave).

---

## Paper 1 — Riproducibilità End-to-End (`outputs/paper1_study/`)

Per riprodurre integralmente la campagna sperimentale del Paper 1 (300 simulazioni fattoriali: 6 celle × 50 seed, più 140 simulazioni di sensibilità parametrica), eseguire nell'ordine:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_paper1_experiments.py   # esegue le 300 simulazioni e richiama automaticamente il ricalcolo statistico
python plot_paper1_figures.py
python run_paper1_sensitivity.py
```

*(Per ricalcolare esclusivamente statistiche, contrasti e tabelle Markdown da `factorial_raw.csv` senza rilanciare le 300 simulazioni, eseguire `python recompute_paper1_stats.py`.)*

Output generati in `outputs/paper1_study/`:
- `factorial_raw.csv`: risultati per singolo seed (300 righe).
- `factorial_summary.csv`, `planned_contrasts.csv`, `exploratory_interactions.csv`: statistiche aggregate, contrasti appaiati (Wilcoxon tramite `scipy.stats.wilcoxon` in modalità automatica con fallback normale, rank-biserial `r_rb`, correzione Holm-Bonferroni) e test esplorativo di interazione `EOD × Local Liquidity`.
- `paper1_tables.md`: tabelle Markdown sincronizzate con i CSV.
- `figures/fig1_factorial_survival_gini.png`, `figures/fig2_monetary_emergence_gs_ratio.png`: figure 300-DPI pronte per la pubblicazione.
- `sensitivity_raw.csv` e `sensitivity_summary.csv`: dati grezzi per seed e riepilogo della griglia di sensibilità su grado di rete, orizzonte di privazione e quota di hoarder.
- `paper/manuscript_paper1.tex` e `paper/paper1_overleaf_bundle.zip`: manoscritto LaTeX e pacchetto Overleaf pronti per la compilazione.
