%% Setup system ------------------------------------------------------------
% MAGI with and without skipMissingComponentOptimization on the TCS setup of
% compare_methods_TCS.m (observed HF, HpT, RpT; HpR, RpH, RF hidden). With the
% option, MAGI skips its joint optimization of the hidden trajectories, theta
% and phi before sampling: the hidden trajectories then start from the mean of
% the observed ones (MagiSolver.cpp, initMissingComponent) and only their GP
% hyperparameters phi are optimized. Requires github.com/wongswk/magi.
clearvars
addpath('C:/Users/yulan/magi-clean/MATLABmagi', 'C:/Users/yulan/magi-clean/MATLABmagi/windows')
                                                                            % generate ODE system object
system = System('model_TCS.txt', 'auxiliary_TCS.txt', FixedParameters=["k2" "k3" "k6" "k8"]);
                                                                            % setup generator
generator = Generator(system, N=1, t=[0 1 3 5:5:50], error_std=.05, D_mult=eps, observed=[3 5:6]);
x_init = [0 0 .2 2.5 0 0] + eps;

nseeds = 10;                                                                % number of repetitions
error_sd = .5;                                                              % parameter initialization variability
variants = [false true];                                                    % skipMissingComponentOptimization
nvar = length(variants);
estimates = zeros(nseeds, system.P, nvar);                                  % allocate parameter estimates, ICs,
ICs = zeros(nseeds, system.K, nvar);                                        % computation times, and model fits
times = zeros(nseeds, nvar);
fits = zeros(nseeds, nvar);

for seed = 1:nseeds
    rng(10*seed+2)
    [data, ground_truth] = generator.generate();                            % generate data

    estimator = EGM(system, data, Knots=[0 3 25], InitialConditions=x_init, ...
                    LB=.1*system.k0', UB=10*system.k0', Sigma=.1);          % (as in compare_methods_TCS.m)

    error = exp(normrnd(0, error_sd, 1, system.P));
    beta_init = error .* system.k0';

    for v = 1:nvar                                                          % same data and starting point for both
        try
            fprintf('seed %d, skipMissingComponentOptimization = %d\n', seed, variants(v))
            out = estimator.estimate_MAGI(beta_init, x_init, struct('skip_missing', variants(v)));

            estimates(seed, :, v) = out.beta;
            ICs(seed, :, v) = out.init;
            times(seed, v) = out.time(2);
            discrepancies = (data.traces - out.fitted(:, data.observed));
            fits(seed, v) = mean(discrepancies.^2 ./ ground_truth.original(:, data.observed), 'all');
        catch ME
            disp(ME.message)                                                % record failure
            estimates(seed, :, v) = 99;
            ICs(seed, :, v) = 99;
            times(seed, v) = 99;
            fits(seed, v) = 99;
        end
    end
end

errors = zeros(nseeds, nvar);                                               % relative estimation errors
for v = 1:nvar
    for seed = 1:nseeds
        errors(seed, v) = eucl_rel(system.k0', estimates(seed, :, v));
    end
    ok = estimates(:, 1, v) ~= 99;
    fprintf('skipMissingComponentOptimization = %d: %d/%d succeeded, time median %.1f s, rel. error median %.3f, fit median %.2e\n', ...
            variants(v), sum(ok), nseeds, median(times(ok, v)), median(errors(ok, v)), median(fits(ok, v)));
end

save('simulation/test_MAGI_skip.mat')                                       % store results
