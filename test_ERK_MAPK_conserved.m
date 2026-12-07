%% Setup system ------------------------------------------------------------
clearvars
% Variant of test_ERK_MAPK_corrected.m using the conservation-reduced model
% (model_ERK_MAPK_conserved.txt): the free species M, KK and P are eliminated
% through the conserved totals M_T, KK_T and P_T, which enter as fixed (known)
% parameters. All 8 remaining states start at zero, so no initial condition
% scan or moiety-conserving process noise is needed.
%
% Measurements: y1 = Mpt  = Mp + Mp_KK + Mp_P + Mp_P_star  (state 1)
%               y2 = Mppt = Mpp + Mpp_P                    (state 2)
%
% Free parameters: EGM's smoothing step cannot correct the fast, tiny complexes
% (they relax to their quasi-steady state within ~1 s), so parameters that only
% set complex levels (k3, h4, binding constants) receive no information from
% the data in the EM-like alternation. Parameters that multiply a complex in
% the measured Mpt/Mppt equations are learnable, provided that complex's level
% hardly depends on the parameter itself (direct QSS elasticity in brackets):
%   k2 (M_KK, -0.01), h2 (Mpp_P, -0.08), h5 (Mp_P_star, -0.33); k4 (Mp_KK, -0.94)
%   is not (and is practically non-identifiable: FIM log-SD ~1.1).
% FIM log-SDs (5% noise, t = 0:250:5000, totals known):
%   k2, h2, h5      : 0.026 0.020 0.076
%   k2, h2, h5, k1  : 0.031 0.086 0.078 0.091  (k1 only sets the M_KK level, with
%                                               elasticity ~0.26 near saturation)

% free_parameters = ["k2" "h2" "h5" "k1"];                                    % drop "k1" if it does not converge
free_parameters = ["k2" "k3" "h2" "h4"];                                    % drop "k1" if it does not converge
totals = ["M_T" "KK_T" "P_T"];                                              % conserved totals (known; keeps the RHS
all_parameters = ["k1" "k_1" "k2" "k3" "k_3" "k4" "h1" "h_1" "h2" "h3" ...  % linear in the free parameters)
                  "h_3" "h4" "h_4" "h5" "h6" "h_6" totals];
fixed = setdiff(all_parameters, free_parameters, 'stable');
                                                                            % generate ODE system object
% system = System('model_ERK_MAPK_conserved.txt', 'auxiliary_ERK_MAPK_conserved.txt', FixedParameters=fixed);
% save('system_ERK_MAPK_conserved.mat', 'system')
load('system_ERK_MAPK_conserved.mat')

sigma = .005;                                                               % EKS process noise (best found)

                                                                            % setup generator
generator = Generator(system, t=0:250:5000, N=1, error_std=.05,  D_mult=eps, observed=["Mpt" "Mppt"]);

nseeds = 5;                                                                % number of repetitions
error_sds = [.25 .5 1];                                                     % initialization variabilities
nerr = length(error_sds);
[estimates_EGM, estimates_TM, beta0_EGM] = deal(zeros(nseeds, system.P, nerr)); % allocate parameter estimates, ICs,
[ICs_EGM, ICs_TM] = deal(zeros(nseeds, system.K, nerr));                    % computation times, and model fits
[times_EGM, times_TM] = deal(zeros(nseeds, 2, nerr));
[fits_EGM, fits_TM] = deal(zeros(nseeds, nerr));

for error_idx = 1:nerr
    for seed = 1:nseeds
        rng(seed)
        [data, ground_truth] = generator.generate();                        % generate data

        x0_init = system.x0';                                               % known (zero) initial conditions

                                                                            % setup estimator
        estimator = EGM(system, data, Knots=500:500:4500, InitialConditions=x0_init, MaxIterationsGM=10, ...
                        Sigma=sigma);

        error = exp(normrnd(0, error_sds(error_idx), 1, system.P));         % perturbed initial parameter estimate
        beta_init = error .* system.k0' %#ok<NOPTS>
        beta0_EGM(seed, :, error_idx) = beta_init;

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
            disp(ME)                                                        % catch any errors, record failure
            estimates_EGM(seed, :, error_idx) = 99*ones(size(system.k0'));
            times_EGM(seed, :, error_idx) = [99 99];
            fits_EGM(seed, error_idx) = 99;
            ICs_EGM(seed, :, error_idx) = 99*ones(size(system.x0'));
        end

        try
            disp('TM')
            out2 = estimator.estimate_TM(beta_init, x0_init + 1e-4);        % estimate using TM

            estimates_TM(seed, :, error_idx) = out2.beta;
            ICs_TM(seed, :, error_idx) = out2.init;
            times_TM(seed, :, error_idx) = out2.time;
            discrepancies_TM = (data.traces - out2.fitted(:, data.observed));
            fits_TM(seed, error_idx) = mean(discrepancies_TM.^2 ./ ...
                                                ground_truth.original(:, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_TM(seed, :, error_idx) = 99*ones(size(system.k0'));
            times_TM(seed, :, error_idx) = [99 99];
            fits_TM(seed, error_idx) = 99;
            ICs_TM(seed, :, error_idx) = 99*ones(size(system.x0'));
        end
    end
end

save(sprintf('simulation/test_ERK_MAPK_conserved_%s.mat', strjoin(free_parameters, '_')))                              % store results
