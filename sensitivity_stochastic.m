%% =========================================================================
%  SENSITIVITY ANALYSIS 
% =========================================================================
clear; clc; close all;

%% ====================== BASELINE PARAMETERS =============================
param_names = {'mu','sigma','nu','gamma','delta','d','epsilon',...
               'omega_s','omega_a','beta_s','beta_a','beta_B','K','Lambda'};

baseline = [0.01, 0.2, 0.5, 0.1, 0.05, 0.01, 0.1,...
            0.5, 0.4, 0.005, 0.004, 0.002, 500, 30];

low  = 0.7 * baseline;    % −30%
high = 1.3 * baseline;    % +30%

k = numel(param_names);
N = 1000;                  % LHS sample size


%% ==================== LHS Sampling ======================================
lhs = lhsdesign(N, k);
samples = low + lhs .* (high - low);


%% ==================== Compute Outputs (R0 + Model) ======================
R0_vals   = zeros(N,1);
Peak_Is   = zeros(N,1);
CumInc    = zeros(N,1);

fprintf("Running %d model simulations...\n", N);

for i = 1:N
    for j = 1:k
        p.(param_names{j}) = samples(i,j);
    end

    % ---- R0 ----
    R0_vals(i) = compute_R0(p);

    % ---- Full model simulation ----
    out = simulate_model(p);
    Peak_Is(i) = out.Peak_Is;
    CumInc(i)  = out.CumInc;
end


%% ====================== PRCC + p-values =================================
[Rparams] = tiedrank(samples);
Rout_R0   = tiedrank(R0_vals);

[PRCC_R0, pvals_R0] = prcc_with_pvalues(Rparams, Rout_R0);


%% ====================== Tornado Plot ====================================
make_tornado(PRCC_R0, pvals_R0, param_names, "R_0 Sensitivity (PRCC)");


%% ====================== Sobol Sensitivity ================================
fprintf("\nRunning Sobol GSA (Saltelli sampling)...\n");

numSobol = 2000;

A = low + rand(numSobol, k) .* (high - low);
B = low + rand(numSobol, k) .* (high - low);
AB = A;

Sobol_R0 = zeros(numSobol,1);
Sobol_A  = zeros(numSobol,1);
Sobol_B  = zeros(numSobol,1);
Sobol_AB = zeros(numSobol, k);

for i = 1:numSobol
    % A samples
    p = make_struct(A(i,:), param_names); 
    Sobol_A(i) = compute_R0(p);

    % B samples
    p = make_struct(B(i,:), param_names); 
    Sobol_B(i) = compute_R0(p);
end

% AB samples
for j = 1:k
    AB = A; 
    AB(:,j) = B(:,j);

    for i = 1:numSobol
        p = make_struct(AB(i,:), param_names);
        Sobol_AB(i,j) = compute_R0(p);
    end
end

Sobol_first  = var(Sobol_B - Sobol_AB)./var(Sobol_A);
Sobol_total  = var(Sobol_A - Sobol_AB)./var(Sobol_A);

%% Plot Sobol
figure;
bar([Sobol_first' Sobol_total'], 'LineWidth',1.5)
xticklabels(param_names); xtickangle(45);
ylabel('Sobol Index');
legend('First Order','Total Order');
title('Sobol Sensitivity Indices for R_0');
grid on;


%% ====================== END MAIN SCRIPT =================================
fprintf("\nAnalysis complete.\n");

%% ========================================================================
%                          HELPER FUNCTIONS
% ========================================================================

%% ---- R0 -------------------------------------------------------------
function R0 = compute_R0(p)

term1 = p.beta_s * p.nu      / (p.d + p.gamma + p.mu);
term2 = p.beta_a * (1-p.nu)  / (p.delta + p.mu);

term3 = p.beta_B / (p.K * p.epsilon) * ...
        ( p.nu      * p.omega_s / (p.d + p.gamma + p.mu) + ...
          (1-p.nu)  * p.omega_a / (p.delta + p.mu) );

R0 = (p.sigma / (p.mu + p.sigma)) * (term1 + term2 + term3);
end

%% ---- Model simulation ------------------------------------------------
function out = simulate_model(p)

y0 = [1480; 10; 5; 3; 0; 2];
tspan = [0 300];

[t, Y] = ode45(@(t,y) rhs(t,y,p), tspan, y0);

S = Y(:,1); E = Y(:,2); Is = Y(:,3); Ia = Y(:,4); R = Y(:,5); B = Y(:,6);
N = S + E + Is + Ia + R;

new_inf = (p.beta_a*S.*Ia./N) + ...
          (p.beta_s*S.*Is./N) + ...
          (p.beta_B*S.*B./(p.K + B));

out.Peak_Is = max(Is);
out.CumInc  = trapz(t,new_inf);
end

%% ---- RHS function ----------------------------------------------------
function dydt = rhs(~, y, p)
S=y(1); E=y(2); Is=y(3); Ia=y(4); R=y(5); B=y(6);
N=S+E+Is+Ia+R;

dS = p.Lambda - (p.beta_a*S*Ia)/N - (p.beta_s*S*Is)/N - ...
     (p.beta_B*S*B)/(p.K+B) - p.mu*S;

dE = (p.beta_a*S*Ia)/N + (p.beta_s*S*Is)/N + ...
     (p.beta_B*S*B)/(p.K+B) - p.sigma*E - p.mu*E;

dIs = p.nu*p.sigma*E - (p.mu + p.d + p.gamma)*Is;
dIa = (1-p.nu)*p.sigma*E - (p.mu + p.delta)*Ia;
dR  = p.gamma*Is + p.delta*Ia - p.mu*R;
dB  = p.omega_s*Is + p.omega_a*Ia - p.epsilon*B;

dydt=[dS; dE; dIs; dIa; dR; dB];
end

%% ---- PRCC with p-values ---------------------------------------------
function [PRCC_vals, pvals] = prcc_with_pvalues(Rparams, Rout)
[k, ~] = size(Rparams);
for i = 1:size(Rparams,2)
    [r,p] = corrcoef(Rparams(:,i), Rout);
    PRCC_vals(i) = r(1,2);
    pvals(i)     = p(1,2);
end
end

%% ---- Tornado plot ----------------------------------------------------
function make_tornado(PRCC_vals, pvals, names, title_text)

[sorted_vals, idx] = sort(PRCC_vals, 'descend');
sorted_names = names(idx);
sig = pvals(idx) < 0.05;

figure; hold on;
b = barh(sorted_vals, 'FaceColor',[0.3 0.5 0.8], 'LineWidth',1.5);

for i = 1:numel(sorted_vals)
    if sig(i)
        plot(sorted_vals(i), i, 'ko', 'MarkerFaceColor','r', 'MarkerSize',8);
    end
end

yticks(1:numel(names));
yticklabels(sorted_names);
xlabel('PRCC');
title(title_text);
grid on;
set(gca,'FontSize',14);
end

%% ---- Convert vector → struct ----------------------------------------
function p = make_struct(vec, names)
for i = 1:length(names)
    p.(names{i}) = vec(i);
end
end
