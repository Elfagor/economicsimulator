"""Esportatore MATLAB (.m + CSV matriciali + modello ABM parametrico standalone)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List
import numpy as np

from ..config import SimulationConfig
from ..models import ItemType, SimulationHistory


def _matlab_escape(text: str) -> str:
    return text.replace("'", "''")


def _matlab_num(val: float) -> str:
    if not math.isfinite(val):
        return "Inf"
    return f"{val:.6g}"


def export_matlab_bundle(
    history: SimulationHistory,
    config: SimulationConfig,
    output_dir: str | Path,
) -> List[Path]:
    """
    Esporta dati matriciali, script di import/plotting MATLAB (load_and_plot_sim.m)
    e un modello ABM MATLAB parametrico standalone (run_abm_model.m).
    """
    ml_dir = Path(output_dir) / "matlab"
    data_dir = ml_dir / "sim_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []

    def _save_csv(filename: str, arr: np.ndarray) -> None:
        p = data_dir / filename
        np.savetxt(p, np.asarray(arr, dtype=float), delimiter=",", fmt="%.6g")
        exported.append(p)

    _save_csv("steps.csv", history.steps[:, None])
    _save_csv("total_available.csv", history.total_available_by_item)
    _save_csv("total_accumulated.csv", history.total_accumulated_by_item)
    _save_csv("mean_desire.csv", history.mean_desire_by_item)
    _save_csv("max_desire.csv", history.max_desire_by_item)
    _save_csv("mean_price.csv", history.mean_price_index_by_item)
    _save_csv("commodity_money_score.csv", history.commodity_money_score)
    _save_csv("active_producers.csv", history.active_producers_by_item)
    _save_csv("agent_wealth.csv", history.agent_wealth_value)
    _save_csv("alive_mask.csv", history.alive_mask.astype(float))
    _save_csv("macro.csv", np.column_stack([
        history.steps, history.days, history.hours,
        history.alive_count, history.trades_per_step, history.gini_wealth,
    ]))

    if history.final_adjacency is not None:
        _save_csv("adjacency.csv", history.final_adjacency.astype(float))
    if history.final_trust is not None:
        _save_csv("trust_matrix.csv", history.final_trust)

    item_names_ml = ", ".join(f"'{_matlab_escape(n)}'" for n in history.item_names)
    item_types_ml = ", ".join(f"'{_matlab_escape(t)}'" for t in history.item_types)
    agent_names_ml = ", ".join(f"'{_matlab_escape(n)}'" for n in history.agent_names)

    # 1. Script MATLAB per caricare e plottare i risultati esportati da Python
    loader_script = f"""%% load_and_plot_sim.m
% Carica le serie temporali esportate dal simulatore Python ({_matlab_escape(config.name)})
% e genera i grafici principali in MATLAB / GNU Octave.
clear; clc; close all;

baseDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(baseDir, 'sim_data');

sim = struct();
sim.name = '{_matlab_escape(config.name)}';
sim.hoursPerDay = {config.hours_per_day};
sim.itemNames = {{{item_names_ml}}};
sim.itemTypes = {{{item_types_ml}}};
sim.agentNames = {{{agent_names_ml}}};

sim.steps = readmatrix(fullfile(dataDir, 'steps.csv'));
sim.days = sim.steps / max(1, sim.hoursPerDay);
sim.totalAvailable = readmatrix(fullfile(dataDir, 'total_available.csv'));
sim.totalAccumulated = readmatrix(fullfile(dataDir, 'total_accumulated.csv'));
sim.meanDesire = readmatrix(fullfile(dataDir, 'mean_desire.csv'));
sim.maxDesire = readmatrix(fullfile(dataDir, 'max_desire.csv'));
sim.meanPrice = readmatrix(fullfile(dataDir, 'mean_price.csv'));
sim.commodityMoneyScore = readmatrix(fullfile(dataDir, 'commodity_money_score.csv'));
sim.activeProducers = readmatrix(fullfile(dataDir, 'active_producers.csv'));
sim.agentWealth = readmatrix(fullfile(dataDir, 'agent_wealth.csv'));
sim.aliveMask = readmatrix(fullfile(dataDir, 'alive_mask.csv'));
sim.macro = readmatrix(fullfile(dataDir, 'macro.csv'));

if isfile(fullfile(dataDir, 'adjacency.csv'))
    sim.adjacency = readmatrix(fullfile(dataDir, 'adjacency.csv'));
end
if isfile(fullfile(dataDir, 'trust_matrix.csv'))
    sim.trust = readmatrix(fullfile(dataDir, 'trust_matrix.csv'));
end

nItems = numel(sim.itemNames);

figure('Name', ['Simulazione Economica - ' sim.name], 'Position', [80 80 1280 820]);
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% 1. Disponibilita
nexttile; hold on; grid on;
for k = 1:nItems
    ls = '-';
    if strcmp(sim.itemTypes{{k}}, 'service'), ls = '--'; end
    plot(sim.days, sim.totalAvailable(:, k), 'LineStyle', ls, 'LineWidth', 1.7, 'DisplayName', sim.itemNames{{k}});
end
title('Beni & Servizi Disponibili nel Tempo');
xlabel('Giorni'); ylabel('Unita disponibili'); legend('Location', 'best');

% 2. Surplus accumulato
nexttile; hold on; grid on;
for k = 1:nItems
    ls = '-';
    if strcmp(sim.itemTypes{{k}}, 'service'), ls = '--'; end
    plot(sim.days, sim.totalAccumulated(:, k), 'LineStyle', ls, 'LineWidth', 1.7, 'DisplayName', sim.itemNames{{k}});
end
title('Surplus Accumulato (Riserva di Valore)');
xlabel('Giorni'); ylabel('Surplus'); legend('Location', 'best');

% 3. Desiderio medio
nexttile; hold on; grid on;
for k = 1:nItems
    ls = '-';
    if strcmp(sim.itemTypes{{k}}, 'service'), ls = '--'; end
    plot(sim.days, sim.meanDesire(:, k), 'LineStyle', ls, 'LineWidth', 1.7, 'DisplayName', sim.itemNames{{k}});
end
title('Livello Medio di Desiderio');
xlabel('Giorni'); ylabel('Desiderio'); legend('Location', 'best');

% 4. Moneta-merce endogena e Gini
nexttile; hold on; grid on;
yyaxis left;
for k = 1:nItems
    if strcmp(sim.itemTypes{{k}}, 'good')
        plot(sim.days, sim.commodityMoneyScore(:, k), 'LineWidth', 1.7, 'DisplayName', ['Moneta: ' sim.itemNames{{k}}]);
    end
end
ylabel('Score Moneta-Merce');
yyaxis right;
plot(sim.days, sim.macro(:, 6), 'k:', 'LineWidth', 1.8, 'DisplayName', 'Gini Ricchezza');
ylabel('Gini');
title('Moneta-Merce Endogena & Disuguaglianza (Gini)');
xlabel('Giorni'); legend('Location', 'best');

% Seconda figura: ricchezza agenti & rete fiducia
figure('Name', ['Ricchezza e Fiducia - ' sim.name], 'Position', [120 120 1200 500]);
tiledlayout(1, 2, 'TileSpacing', 'compact');

nexttile;
plot(sim.days, sim.agentWealth, 'LineWidth', 1.3);
grid on; title('Ricchezza Individuale degli Agenti');
xlabel('Giorni'); ylabel('Ricchezza stimata');

nexttile;
if isfield(sim, 'trust')
    imagesc(sim.trust, [0 1]); colorbar;
    title('Matrice Finale di Fiducia / Reputazione');
    xlabel('Venditore'); ylabel('Compratore');
end
"""
    loader_path = ml_dir / "load_and_plot_sim.m"
    loader_path.write_text(loader_script, encoding="utf-8")
    exported.append(loader_path)

    # 2. Modello ABM parametrico standalone generato dalla configurazione corrente
    n_ag = len(config.agents)
    n_it = len(config.items)

    is_service_vec = ", ".join("1" if it.item_type == ItemType.SERVICE else "0" for it in config.items)
    durability_vec = ", ".join(_matlab_num(it.durability) for it in config.items)
    base_val_vec = ", ".join(_matlab_num(it.base_value) for it in config.items)

    prod_item_vec = ", ".join(
        str(ag.produced_item + 1) if ag.produced_item is not None else "0"
        for ag in sorted(config.agents, key=lambda a: a.agent_id)
    )
    prod_qty_vec = ", ".join(
        _matlab_num(ag.production_qty) for ag in sorted(config.agents, key=lambda a: a.agent_id)
    )

    req_rows = []
    z_rows = []
    for ag in sorted(config.agents, key=lambda a: a.agent_id):
        req_rows.append(", ".join(_matlab_num(ag.consumption_qty.get(k, 0.0)) for k in range(n_it)))
        z_rows.append(", ".join(_matlab_num(ag.max_deprivation_hours.get(k, math.inf)) for k in range(n_it)))
    req_mat_ml = ";\n    ".join(req_rows)
    z_mat_ml = ";\n    ".join(z_rows)

    standalone_script = f"""%% run_abm_model.m
% Modello ABM economico parametrico standalone esportato da '{_matlab_escape(config.name)}'
% Include: asimmetria beni/servizi, scadenza servizi a fine giornata, urgenza biologica
% iperbolica x(t) = x0 / (z - dt)^alpha, baratto bilaterale e morte per privazione.
clear; clc;

rng({config.seed});

%% --- Parametri Generali ---
numDays = {config.num_days};
hoursPerDay = {config.hours_per_day};
totalSteps = numDays * hoursPerDay;
nAgents = {n_ag};
nItems = {n_it};

itemNames = {{{item_names_ml}}};
isService = [{is_service_vec}];      % 1 = servizio (deperibile EOD, solo produttore), 0 = bene
durability = [{durability_vec}];
baseValue = [{base_val_vec}];

prodItem = [{prod_item_vec}];        % 0 = nessun item prodotto
prodQty = [{prod_qty_vec}];

% Matrici (nAgents x nItems)
reqQty = [
    {req_mat_ml}
];
zMaxHours = [
    {z_mat_ml}
];

useHyperbolicUrgency = {'true' if config.urgency_mode == 'hyperbolic' else 'false'};
x0 = {config.base_bid_increment_x0};
alphaUrg = {config.urgency_alpha};
epsUrg = {config.urgency_epsilon};
resellGoodsByAnyone = {'true' if config.resell_goods_by_anyone else 'false'};
servicesProducerOnly = {'true' if config.services_producer_only else 'false'};
servicesExpireEOD = {'true' if config.services_expire_eod else 'false'};

%% --- Stato Agenti ---
alive = true(nAgents, 1);
inventory = zeros(nAgents, nItems);
deprivation = zeros(nAgents, nItems);
bidVal = repmat(baseValue, nAgents, 1);
askVal = repmat(baseValue, nAgents, 1);

% Storico
histAvail = zeros(totalSteps, nItems);
histDesire = zeros(totalSteps, nItems);
histAlive = zeros(totalSteps, 1);

%% --- Loop Orario ---
for step = 1:totalSteps
    hour = mod(step - 1, hoursPerDay);
    hoursLeft = hoursPerDay - 1 - hour;

    % 1. Produzione ad inizio giornata
    if hour == 0
        for i = 1:nAgents
            if alive(i) && prodItem(i) > 0
                inventory(i, prodItem(i)) = inventory(i, prodItem(i)) + prodQty(i);
            end
        end
    end

    % 2. Baratto bilaterale tra agenti vivi
    order = randperm(nAgents);
    for idx = 1:nAgents
        b = order(idx);
        if ~alive(b), continue; end
        for k = 1:nItems
            need = max(0, reqQty(b, k) - inventory(b, k));
            if need <= 0, continue; end
            for s = randperm(nAgents)
                if s == b || ~alive(s), continue; end
                if isService(k) && servicesProducerOnly && prodItem(s) ~= k, continue; end
                if ~isService(k) && ~resellGoodsByAnyone && prodItem(s) ~= k, continue; end
                sSurplus = max(0, inventory(s, k) - reqQty(s, k));
                if sSurplus < 1, continue; end

                for m = 1:nItems
                    if m == k, continue; end
                    if isService(m) && servicesProducerOnly && prodItem(b) ~= m, continue; end
                    if ~isService(m) && ~resellGoodsByAnyone && prodItem(b) ~= m, continue; end
                    bSurplus = max(0, inventory(b, m) - reqQty(b, m));
                    if bSurplus < 1, continue; end

                    % Accettabilita venditore per pagamento m
                    sNeedM = max(0, reqQty(s, m) - inventory(s, m));
                    if sNeedM > 0
                        sValM = bidVal(s, m);
                    elseif isService(m) == 0 && resellGoodsByAnyone
                        sValM = baseValue(m) * durability(m) * 0.5;
                    else
                        sValM = 0;
                    end
                    if sValM <= 0, continue; end

                    sAskK = askVal(s, k);
                    if isService(k) && servicesExpireEOD
                        sAskK = sAskK * max(0.08, (hoursLeft / hoursPerDay)^1.5);
                    end
                    bMax = bidVal(b, k) / max(1e-6, askVal(b, m));
                    sMin = sAskK / sValM;
                    if bMax >= sMin
                        ratio = sqrt(bMax * sMin);
                        qk = floor(min([need, sSurplus, bSurplus / max(1e-6, ratio)]));
                        if qk >= 1
                            qm = max(1, round(qk * ratio));
                            if qm <= bSurplus
                                inventory(s, k) = inventory(s, k) - qk;
                                inventory(b, k) = inventory(b, k) + qk;
                                inventory(b, m) = inventory(b, m) - qm;
                                inventory(s, m) = inventory(s, m) + qm;
                                need = max(0, need - qk);
                                break;
                            end
                        end
                    end
                end
                if need <= 0, break; end
            end
        end
    end

    % 3. Aggiornamento urgenza biologica, desiderio e mortalita
    desireMat = zeros(nAgents, nItems);
    for i = 1:nAgents
        if ~alive(i), continue; end
        for k = 1:nItems
            if reqQty(i, k) <= 0, continue; end
            if inventory(i, k) >= reqQty(i, k)
                deprivation(i, k) = 0;
                bidVal(i, k) = 0.85 * bidVal(i, k) + 0.15 * baseValue(k);
            else
                if useHyperbolicUrgency && isfinite(zMaxHours(i, k))
                    remT = max(epsUrg, zMaxHours(i, k) - deprivation(i, k));
                    xRate = min(10.0, x0 * (1.0 / remT)^alphaUrg);
                else
                    xRate = x0;
                end
                bidVal(i, k) = min(baseValue(k) * 500, bidVal(i, k) * (1 + xRate));
                deprivation(i, k) = deprivation(i, k) + 1;
                desireMat(i, k) = (bidVal(i, k) / baseValue(k)) * (1 + deprivation(i, k));
                if isfinite(zMaxHours(i, k)) && deprivation(i, k) >= zMaxHours(i, k)
                    alive(i) = false;
                    inventory(i, :) = 0;
                    break;
                end
            end
        end
    end

    % 4. Consumo a fine giornata e scadenza servizi
    if hour == hoursPerDay - 1
        for i = 1:nAgents
            if ~alive(i), continue; end
            for k = 1:nItems
                used = min(inventory(i, k), reqQty(i, k));
                inventory(i, k) = inventory(i, k) - used;
                if isService(k) && servicesExpireEOD
                    inventory(i, k) = 0;
                elseif ~isService(k)
                    inventory(i, k) = inventory(i, k) * durability(k);
                end
            end
        end
    end

    histAvail(step, :) = sum(inventory, 1);
    if any(alive)
        histDesire(step, :) = mean(desireMat(alive, :), 1);
    end
    histAlive(step) = sum(alive);
end

daysVec = (1:totalSteps) / hoursPerDay;
figure('Name', 'Modello ABM Standalone MATLAB');
tiledlayout(2, 1);
nexttile; plot(daysVec, histAvail, 'LineWidth', 1.5); grid on;
title('Beni/Servizi Disponibili'); legend(itemNames);
nexttile; plot(daysVec, histDesire, 'LineWidth', 1.5); grid on;
title('Livello Medio di Desiderio'); legend(itemNames);
"""
    standalone_path = ml_dir / "run_abm_model.m"
    standalone_path.write_text(standalone_script, encoding="utf-8")
    exported.append(standalone_path)

    return exported
