% plot_journal_results.m
% Carica all_runs_raw.csv e summary_stats.csv e rigenera le figure del paper a 300 DPI (PNG & PDF)
clear; clc; close all;
baseDir = fileparts(fileparts(mfilename('fullpath')));
figOutDir = fullfile(baseDir, 'figures');
raw = readtable(fullfile(baseDir, 'all_runs_raw.csv'));
sumTbl = readtable(fullfile(baseDir, 'summary_stats.csv'));
disp(sumTbl(:, {'study','treatment','n_agents','seeds','surv_mean','surv_sd','gini_mean','rebellions_mean','p_mwu_vs_base'}));

% --- Figure 1B & 1C: Study 1 Goods vs Services & Endogenous Money ---
s1 = sumTbl(strcmp(sumTbl.study, 'Study1'), :);
f1 = figure('Name', 'Study 1 Goods vs Services', 'Position', [60 60 1100 460], 'Color', 'w');
subplot(1,2,1);
bar([s1.surv_mean, s1.indirect_pct_mean]); grid on;
set(gca, 'XTick', 1:height(s1), 'XTickLabel', strrep(s1.treatment, '_', '\_'), 'XTickLabelRotation', 15);
legend({'Survival (%)', 'Indirect Resales (%)'}, 'Location', 'best'); title('Study 1: Survival & Indirect Resales');
subplot(1,2,2);
bar([s1.goods_prod_wealth, s1.service_prod_wealth]); grid on;
set(gca, 'XTick', 1:height(s1), 'XTickLabel', strrep(s1.treatment, '_', '\_'), 'XTickLabelRotation', 15);
legend({'Goods Producers', 'Service Producers'}, 'Location', 'best'); title('Study 1: Producer Wealth Gap');
exportgraphics(f1, fullfile(figOutDir, 'matlab_fig1_study1.png'), 'Resolution', 300);
exportgraphics(f1, fullfile(figOutDir, 'matlab_fig1_study1.pdf'), 'ContentType', 'vector');

% --- Figure 3: Study 3 Institutional Ablation ---
s3 = sumTbl(strcmp(sumTbl.study, 'Study3'), :);
f3 = figure('Name', 'Study 3 Institutional Ablation', 'Position', [80 80 1200 520], 'Color', 'w');
barh(s3.surv_mean); hold on;
errorbar(s3.surv_mean, 1:height(s3), s3.surv_sd, 'horizontal', 'k.', 'LineWidth', 1.4);
set(gca, 'YTick', 1:height(s3), 'YTickLabel', strrep(s3.treatment, '_', '\_'));
xlabel('Survival (%)'); title('Study 3: Institutional & Behavioral Ablation (Mean +- SD)'); grid on;
exportgraphics(f3, fullfile(figOutDir, 'matlab_fig3_study3.png'), 'Resolution', 300);
exportgraphics(f3, fullfile(figOutDir, 'matlab_fig3_study3.pdf'), 'ContentType', 'vector');

% --- Figure 4: Study 4 Scalability N=100, 500, 1000 ---
regimes = {'LaissezFaire', 'Altruism', 'Redistribution', 'Rebellion', 'RedistPlusReb'};
s3_tr = {'S3_1_LaissezFaire', 'S3_2_Altruism', 'S3_3_Redistribution_12pct', 'S3_5_Rebellion_Only', 'S3_6_Redist12_Plus_Rebellion'};
M_surv = zeros(5, 3); M_gini = zeros(5, 3);
for i = 1:5
    M_surv(i,1) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study3') & strcmp(sumTbl.treatment, s3_tr{i}));
    M_surv(i,2) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study4_500') & strcmp(sumTbl.treatment, ['S4_500_' regimes{i}]));
    M_surv(i,3) = sumTbl.surv_mean(strcmp(sumTbl.study,'Study4_1000') & strcmp(sumTbl.treatment, ['S4_1000_' regimes{i}]));
    M_gini(i,1) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study3') & strcmp(sumTbl.treatment, s3_tr{i}));
    M_gini(i,2) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study4_500') & strcmp(sumTbl.treatment, ['S4_500_' regimes{i}]));
    M_gini(i,3) = sumTbl.gini_mean(strcmp(sumTbl.study,'Study4_1000') & strcmp(sumTbl.treatment, ['S4_1000_' regimes{i}]));
end
f4 = figure('Name', 'Study 4 Scalability', 'Position', [80 80 1200 480], 'Color', 'w');
subplot(1,2,1); bar(M_surv); grid on; ylabel('Survival (%)'); title('Survival by Scale');
set(gca, 'XTickLabel', regimes, 'XTickLabelRotation', 18); legend({'N=100','N=500','N=1000'}, 'Location', 'best');
subplot(1,2,2); bar(M_gini); grid on; ylabel('Wealth Gini'); title('Inequality (Gini) by Scale');
set(gca, 'XTickLabel', regimes, 'XTickLabelRotation', 18); legend({'N=100','N=500','N=1000'}, 'Location', 'best');
exportgraphics(f4, fullfile(figOutDir, 'matlab_fig4_study4.png'), 'Resolution', 300);
exportgraphics(f4, fullfile(figOutDir, 'matlab_fig4_study4.pdf'), 'ContentType', 'vector');
