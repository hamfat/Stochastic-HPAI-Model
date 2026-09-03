%% ============================================================
%  FAST PARTICLE MCMC (PMMH)
%  CATTLE–ENVIRONMENT MODEL 
% ============================================================

clear; clc; close all;
rng(1);

%% ------------------------------------------------------------
%  Load data
% -------------------------------------------------------------
data   = readtable('cattle_count.csv');
t_data = data.time(:);
Ic_obs = data.cattle_cases(:);
Nt     = length(t_data);

%% ------------------------------------------------------------
%  Initial conditions
% -------------------------------------------------------------
y0 = [1000; 1; Ic_obs(1); 1; 0; 1];

%% ------------------------------------------------------------
%  Fixed parameters
% -------------------------------------------------------------
par.Lambda = 30;
par.mu     = 0.021;
par.K      = 500;
par.gamma  = 0.5;
par.delta  = 0.2;
par.d      = 0.01;
par.eps    = 0.114;

%% ------------------------------------------------------------
%  Parameters to estimate
% -------------------------------------------------------------
%p0 = [0.6; 0.05; 0.2; 0.2; 0.05; 0.2; 0.2];
p0 = [0.2; 0.015; 0.02; 0.195; 0.05; 0.2; 0.2];

param_names = {'beta_s','beta_a','beta_B','sigma','nu','omega_s','omega_a'};

%% ------------------------------------------------------------
%  PMMH settings (FAST)
% -------------------------------------------------------------
n_iter      = 4000;     % ↓ reduced
n_particles =100 ;       % ↓ reduced
sigma_obs   =10 ;       % observation noise

proposal_sd = 0.15 * p0;

chain   = zeros(n_iter,length(p0));
loglike = zeros(n_iter,1);

chain(1,:) = p0';

loglike(1) = particle_loglik_fast(p0,t_data,y0,Ic_obs,par,n_particles,sigma_obs);

fprintf('Initial log-likelihood: %.2f\n',loglike(1));

%% ------------------------------------------------------------
%  PMMH loop
% -------------------------------------------------------------
for i = 2:n_iter

    p_curr = chain(i-1,:)';
    p_prop = p_curr .* exp(proposal_sd .* randn(size(p_curr)));

    if any(p_prop<=0) || any(~isfinite(p_prop))
        chain(i,:) = chain(i-1,:);
        loglike(i) = loglike(i-1);
        continue
    end

    ll_prop = particle_loglik_fast(p_prop,t_data,y0,Ic_obs,par,...
                                   n_particles,sigma_obs);

    if log(rand) < (ll_prop - loglike(i-1))
        chain(i,:) = p_prop';
        loglike(i) = ll_prop;
    else
        chain(i,:) = chain(i-1,:);
        loglike(i) = loglike(i-1);
    end

    if mod(i,500)==0
        fprintf('PMMH iteration %d / %d\n',i,n_iter);
    end
end

%% ------------------------------------------------------------
%  Posterior summaries
% -------------------------------------------------------------
burnin = floor(0.3*n_iter);
post   = chain(burnin:end,:);

mean_post = mean(post);
CI        = prctile(post,[2.5 97.5]);

disp('=== Posterior Summary (PMMH) ===')
for i=1:length(p0)
    fprintf('%10s : mean = %.6f, 95%% CI = [%.6f, %.6f]\n', ...
        param_names{i}, mean_post(i), CI(1,i), CI(2,i));
end

%% ------------------------------------------------------------
%  Posterior predictive (I_c)
% -------------------------------------------------------------
idx = randsample(size(post,1),200);
Yc  = zeros(Nt,length(idx));

for k=1:length(idx)
    p = post(idx(k),:)';
    [~,Y] = ode45(@(t,y) cattle_env_ode(t,y,p,par),t_data,y0);
    Yc(:,k) = Y(:,3);
end

Ic_mean = mean(Yc,2);
Ic_CI   = prctile(Yc,[2.5 97.5],2);

figure; hold on;
fill([t_data; flipud(t_data)], ...
     [Ic_CI(:,1); flipud(Ic_CI(:,2))], ...
     [0.8 0.85 1],'EdgeColor','none','FaceAlpha',0.4);
plot(t_data,Ic_mean,'b','LineWidth',2)
plot(t_data,Ic_obs,'ko','MarkerFaceColor','k')
xlabel('Time'); ylabel('Infectious cattle (I_s)')
title('Posterior Predictive (Fast PMMH)')
legend('95% CI','Posterior mean','Observed')
grid on

%% ------------------------------------------------------------
%  Diagnostics
% -------------------------------------------------------------
figure('Name','Trace plots');
for i=1:length(p0)
    subplot(4,2,i)
    plot(post(:,i))
    title(param_names{i})
end

figure('Name','Posterior histograms');
for i=1:length(p0)
    subplot(4,2,i)
    histogram(post(:,i),'Normalization','pdf')
    title(param_names{i})
end

%% ============================================================
%  LOCAL FUNCTIONS
% ============================================================

function dydt = cattle_env_ode(~,y,p,par)

    S=y(1); E=y(2); Ic=y(3); Ia=y(4); R=y(5); B=y(6);
    beta_s=p(1); beta_a=p(2); beta_B=p(3);
    sigma=p(4);  nu=p(5); omega_s=p(6); omega_a=p(7);

    N=S+E+Ic+Ia+R;

    dS = par.Lambda - beta_s*S*Ic/N - beta_a*S*Ia/N ...
         - beta_B*S*(B/(par.K+B)) - par.mu*S;

    dE = beta_s*S*Ic/N + beta_a*S*Ia/N ...
         + beta_B*S*(B/(par.K+B)) - sigma*E - par.mu*E;

    dIc = nu*sigma*E - (par.mu+par.d+par.gamma)*Ic;
    dIa = (1-nu)*sigma*E - (par.mu+par.d+par.delta)*Ia;
    dR  = par.gamma*Ic + par.delta*Ia - par.mu*R;
    dB  = omega_s*Ic + omega_a*Ia - par.eps*B;

    dydt=[dS;dE;dIc;dIa;dR;dB];
end

function loglik = particle_loglik_fast(p,t_data,y0,Ic_obs,par,Np,sigma_obs)

    Nt = length(t_data);
    Xc = zeros(Nt,Np);

    % ---- propagate particles (one ODE per particle) ----
    for j=1:Np
        [~,Y] = ode45(@(t,y) cattle_env_ode(t,y,p,par),t_data,y0);
        Xc(:,j) = Y(:,3);
    end

    loglik = 0;

    for k=2:Nt
        w = exp(-0.5*((Ic_obs(k)-Xc(k,:))/sigma_obs).^2) ...
            /(sqrt(2*pi)*sigma_obs);

        sw = sum(w);
        if sw==0 || ~isfinite(sw)
            loglik = -Inf;
            return
        end

        loglik = loglik + log(sw/Np);
    end
end
