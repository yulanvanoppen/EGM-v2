%% Setup system ------------------------------------------------------------
% Michaelis-Menten kinetics: Goodwin oscillator with Michaelis-Menten
% degradation (Gonze et al. 2005), non-dimensionalized so that every parameter
% enters linearly (model_goodwin_MM.txt). Degradation is written as fast
% enzyme-substrate binding (complex fractions thx, thy, thz) and repression as
% fast promoter binding (phi); these four states are hidden. The proteins x, y,
% z are observed: the measurements K2*x, K4*y, K6*z have known Michaelis
% constants K2 = K4 = K6 = 1 nM. Estimated:
%     a1 = v1/v2, a3 = k3*K2/v2, a5 = k5*K4/v2, nu4 = v4/v2, nu6 = v6/v2,
% from which v1, k3, v4, k5, v6 follow given v2 (time unit tau = (v2/K2)*t,
% i.e. 0.35 per hour; the oscillation period is 8.37 tau or 24 h).
% psi = 5.882*(K6/K1)^4 is fixed (K1 known): on the limit cycle z stays well
% above K1, repression is nearly saturated, and a1 and psi are only practically
% identifiable as a1/psi (Fisher information: ~40% relative SE when both free).
% Data start on the limit cycle and cover three periods, sampled every 1/8 tau
% (about 21 min); with coarser grids (dt = .5 tau) the Savitzky-Golay
% derivatives in EGM flatten the oscillation and bias a3 and nu4 downwards.
clearvars
                                                                            % generate ODE system object
system = System('model_goodwin_MM.txt', 'auxiliary_goodwin_MM.txt', FixedParameters="psi");
save('system_goodwin_MM.mat', 'system')
load('system_goodwin_MM.mat')
                                                                            % setup generator (multiplicative noise)
generator = Generator(system, N=1, t=0:.125:25, error_std=.025, D_mult=eps, observed=1:3);

nseeds = 100;                                                               % number of repetitions
error_sds = [.25 .5 1];                                                     % parameter initialization variabilities
nerr = length(error_sds);
[estimates_EGM, estimates_TM] = deal(zeros(nseeds, system.P, nerr));        % allocate parameter estimates, ICs,
[ICs_EGM, ICs_TM] = deal(zeros(nseeds, system.K, nerr));                    % computation times, and model fits
[times_EGM, times_TM] = deal(zeros(nseeds, 2, nerr));
[fits_EGM, fits_TM] = deal(zeros(nseeds, nerr));

lb = .1 * system.k0';                                                       % wide bounds (as in test_TCS.m), equal
ub = 10 * system.k0';                                                       % for both methods
psi = 5.882;                                                                % known (fixed) promoter binding constant

for error_idx = 1:nerr
    for seed = 1:nseeds
        rng(seed)
        [data, ground_truth] = generator.generate();                        % generate data

        error = exp(normrnd(0, error_sds(error_idx), 1, system.P));         % perturbed initial parameter estimate
        beta_init = error .* system.k0' %#ok<NOPTS>

        x0_obs = data.traces(1, :);                                         % IC guess: observed proteins from the first
        x0_init = [x0_obs, x0_obs ./ (1 + x0_obs), ...                      % measurement, hidden binding fractions at
                   psi*x0_obs(3)^4 / (psi*x0_obs(3)^4 + 5.882)];            % quasi-steady state given those

                                                                            % setup estimator
        estimator = EGM(system, data, InitialConditions=x0_init, LB=lb, UB=ub);

        try
            disp('EGM')
            out1 = estimator.estimate(beta_init);                           % estimate using EGM

            estimates_EGM(seed, :, error_idx) = out1.beta;                  % store parameter estimates and ICs
            ICs_EGM(seed, :, error_idx) = out1.init;
            times_EGM(seed, :, error_idx) = out1.time;                      % store computation times
            discrepancies_EGM = (data.traces - out1.fitted(:, data.observed));% store model fits
            fits_EGM(seed, error_idx) = mean(discrepancies_EGM.^2 ./ ...
                                                ground_truth.original(:, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_EGM(seed, :, error_idx) = 99*ones(1, system.P);
            times_EGM(seed, :, error_idx) = [99 99];
            fits_EGM(seed, error_idx) = 99;
            ICs_EGM(seed, :, error_idx) = 99*ones(1, system.K);
        end

        try
            disp('TM')
            out2 = estimator.estimate_TM(beta_init, x0_init);               % estimate using TM

            estimates_TM(seed, :, error_idx) = out2.beta;
            ICs_TM(seed, :, error_idx) = out2.init;
            times_TM(seed, :, error_idx) = out2.time;
            discrepancies_TM = (data.traces - out2.fitted(:, data.observed));
            fits_TM(seed, error_idx) = mean(discrepancies_TM.^2 ./ ...
                                                ground_truth.original(:, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_TM(seed, :, error_idx) = 99*ones(1, system.P);
            times_TM(seed, :, error_idx) = [99 99];
            fits_TM(seed, error_idx) = 99;
            ICs_TM(seed, :, error_idx) = 99*ones(1, system.K);
        end
    end
end

save('simulation/test_goodwin_MM.mat')                                      % store results
