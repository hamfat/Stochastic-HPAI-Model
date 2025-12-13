%% ============================================================
%  Program: SDE SIS-Environmental Model (6 Equations)
%  Method: Euler–Maruyama (similar to Program 3)
%  ============================================================

clear; close all; clc;
rng(1);     % reproducible runs

%% ------------------------------------------------------------
% Parameters
%% ------------------------------------------------------------
params.mu       = 0.01;     
params.sigma    = 0.2;      
params.nu       = 0.5;      
params.gamma    = 0.1;     
params.delta    = 0.05;    
params.d        = 0.01;     
params.epsilon  = 0.1;      
params.omega_s  = 0.5;     
params.omega_a  = 0.4;     
params.beta_s   = 0.005;    
params.beta_a   = 0.004;   
params.beta_B   = 0.002;    
params.K        = 500;      
params.Lambda   = 30;       

% Initial conditions  [S; E; Is; Ia; R; B]
y0 = [1480; 10; 5; 3; 0; 2];

% Time setup
dt = 0.01;
Tfinal = 500;
t = 0:dt:Tfinal;
Nt = length(t);
sim = 3;     % number of sample paths

%% ------------------------------------------------------------
% Noise intensities σ_S, σ_E, σ_s, σ_a, σ_B
% (you may change these if needed)
%% ------------------------------------------------------------
sigma_S = 0.1;
sigma_E = 0.1;
sigma_s = 0.1;
sigma_a = 0.1;
sigma_B = 0.1;

%% ------------------------------------------------------------
% Drift function f(y)
%% ------------------------------------------------------------
f = @(y) [ ...
    params.Lambda ...
       - params.beta_s * y(1)*y(3)/sum(y(1:5)) ...
       - params.beta_a * y(1)*y(4)/sum(y(1:5)) ...
       - params.beta_B * y(1)*y(6)/(params.K + y(6)) ...
       - params.mu * y(1);                                                      % S

    params.beta_s * y(1)*y(3)/sum(y(1:5)) ...
       + params.beta_a * y(1)*y(4)/sum(y(1:5)) ...
       + params.beta_B * y(1)*y(6)/(params.K + y(6)) ...
       - params.sigma * y(2) ...
       - params.mu * y(2);                                                      % E

    params.nu * params.sigma * y(2) ...
       - (params.mu + params.d + params.gamma) * y(3);                          % I_s

    (1 - params.nu) * params.sigma * y(2) ...
       - (params.delta + params.mu) * y(4);                                     % I_a

    params.gamma*y(3) + params.delta*y(4) - params.mu * y(5);                   % R

    params.omega_s*y(3) + params.omega_a*y(4) ...
       - params.epsilon * y(6) ];                                               % B
       

%% ------------------------------------------------------------
% Diffusion matrix G(y)
%% ------------------------------------------------------------
G = @(y) diag([ ...
    sigma_S * y(1), ...
    sigma_E * y(2), ...
    sigma_s * y(3), ...
    sigma_a * y(4), ...
    0, ...                 % R has no noise term
    sigma_B * y(6) ]);


%% ============================================================
%  SDE Simulation (3 sample paths)
%  ============================================================

figure; hold on;
colors = lines(sim);

for k = 1:sim

    Y = zeros(6, Nt);
    Y(:,1) = y0;

    for n = 1:Nt-1
        drift = f(Y(:,n));
        dW    = sqrt(dt) * randn(6,1);
        noise = G(Y(:,n)) * dW;

        Y(:,n+1) = Y(:,n) + drift*dt + noise;

        % prevent negative values
        Y(:,n+1) = max(Y(:,n+1),0);
    end

    % Plot symptomatic infections Is(t)
    plot(t, Y(3,:), 'LineWidth', 1.7, 'Color', colors(k,:));
end


%% ============================================================
%  Deterministic solution (Euler method)
%  ============================================================

Ydet = zeros(6, Nt);
Ydet(:,1) = y0;

for n = 1:Nt-1
    Ydet(:,n+1) = Ydet(:,n) + f(Ydet(:,n))*dt;
end

plot(t, Ydet(3,:), 'k--', 'LineWidth', 2);

xlabel('Time');
ylabel('I_s(t) -- Number of Symptomatic Infected');
title('SDE Model: 3 Sample Paths and Deterministic Solution');
legend('Path 1','Path 2','Path 3','Deterministic','Location','best');
grid on;
hold off;
