
clear; close all;
rng(1);

%% ---------------------- Parameters --------------------------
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

% Initial conditions
y0 = [1480; 10; 5; 3; 0; 2];
N = sum(y0);

%% ---------------------- Noise Intensities --------------------
noise_list = [0, 0.05, 0.10, 0.20];
sim_paths = 3;                        % three stochastic paths

%% ---------------------- Time settings ------------------------
dt = 0.01;
T  = 500;
Tsteps = round(T/dt);
t = 0:dt:T;

%% ========================================================================
%                    DETERMINISTIC 
% ========================================================================

Ydet = zeros(6, Tsteps+1);
Ydet(:,1) = y0;

for k = 1:Tsteps
    S  = Ydet(1,k); E  = Ydet(2,k);
    Is = Ydet(3,k); Ia = Ydet(4,k);
    R  = Ydet(5,k); B  = Ydet(6,k);

    lambda_inf = params.beta_s * S*Is/N + ...
                 params.beta_a * S*Ia/N + ...
                 params.beta_B * S*B/(params.K+B);

    fS  = params.Lambda - lambda_inf - params.mu*S;
    fE  = lambda_inf - params.sigma*E - params.mu*E;
    fIs = params.nu*params.sigma*E - (params.mu + params.d + params.gamma)*Is;
    fIa = (1-params.nu)*params.sigma*E - (params.delta+params.mu)*Ia;
    fR  = params.gamma*Is + params.delta*Ia - params.mu*R;
    fB  = params.omega_s*Is + params.omega_a*Ia - params.epsilon*B;

    Ydet(:,k+1) = Ydet(:,k) + dt*[fS; fE; fIs; fIa; fR; fB];
end


%% ========================================================================
%                   STOCHASTIC SIMULATIONS FOR EACH NOISE LEVEL
% ========================================================================

compartment_names = ["Susceptible","Exposed","Symptomatic","Asymptomatic","Removed","Environment"];

for noise_id = 1:length(noise_list)

    sigma_val = noise_list(noise_id);

    % Assign SAME sigma to all compartments
    sigma = [sigma_val; sigma_val; sigma_val; sigma_val; 0; sigma_val];

    figure('Name',sprintf('Noise σ = %.2f',sigma_val),'Position',[50 50 1200 900]);

    % One figure with 6 subplots
    for comp = 1:6
        subplot(3,2,comp); hold on;
        title(sprintf('%s (Noise = %.2f)', compartment_names(comp), sigma_val));
        xlabel('Time (days)');
        ylabel(compartment_names(comp));
        grid on;

        % Plot deterministic curve
        plot(t, Ydet(comp,:), 'k--', 'LineWidth', 2);

        %% --- Simulate 3 SDE sample paths ---
        for s = 1:sim_paths

            Y = zeros(6, Tsteps+1);
            Y(:,1) = y0;

            for k = 1:Tsteps

                S  = Y(1,k); E  = Y(2,k);
                Is = Y(3,k); Ia = Y(4,k);
                R  = Y(5,k); B  = Y(6,k);

                % Drift
                lambda_inf = params.beta_s * S*Is/N + ...
                             params.beta_a * S*Ia/N + ...
                             params.beta_B * S*B/(params.K+B);

                f = [params.Lambda - lambda_inf - params.mu*S; ...
                     lambda_inf - params.sigma*E - params.mu*E; ...
                     params.nu*params.sigma*E - (params.mu+params.d+params.gamma)*Is; ...
                     (1-params.nu)*params.sigma*E - (params.delta + params.mu)*Ia; ...
                     params.gamma*Is + params.delta*Ia - params.mu*R; ...
                     params.omega_s*Is + params.omega_a*Ia - params.epsilon*B];

                % Diffusion (vector)
                g = sigma .* [S; E; Is; Ia; R; B];

                dW = sqrt(dt)*randn(6,1);

                % Euler–Maruyama
                Y(:,k+1) = Y(:,k) + dt*f + g.*dW;

                % Prevent negative states
                Y(:,k+1) = max(Y(:,k+1), 0);

            end

            plot(t, Y(comp,:), 'LineWidth', 1.4);
        end

        legend('Deterministic','Sample Path 1','Sample Path 2','Sample Path 3','Location','best');
    end
end

