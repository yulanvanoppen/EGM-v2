%% Setup ---------------------------------------------------------------------
% Computing time and accuracy of EGM with the plug-in E-step (eq. 10/S42, the
% default) against EGM with a Monte Carlo E-step (section S6, eqs. S40-S41)
% using 10 and 100 samples of the hidden trajectories from the EKS. System and
% settings as in accuracy_GLV_methods.m: generalized Lotka-Volterra, only X3
% observed, dt = .5 on [0, 10], 2% noise, 100 seeds, initial conditions and
% parameter estimates log-normal around the truth (sd 0.25).
%
% The Monte Carlo draws are fixed across EM iterations (common random numbers)
% and the initial-condition scan uses the plug-in E-step for all variants.
% rng(seed) is reset before every method, so each run is reproducible on its own.
%
% Results are saved after every seed; rerunning resumes where it stopped.
clearvars

system = System('model_GLV.txt', 'auxiliary_GLV.txt', FixedParameters = ["r"]);

dt = .5;                                                                    % sampling interval
noise = .02;                                                                % noise level
error_sd = .25;                                                             % initialization variability
nseeds = 100;

methods = ["EGM" "MC10" "MC100"];
samples = struct('EGM', 0, 'MC10', 10, 'MC100', 100);                       % SamplesMC per method (0: plug-in)
outfile = sprintf('simulation/accuracy_GLV_MC_dt%g_noise%g.mat', dt, noise);


%% Allocate (or resume) ------------------------------------------------------
if isfile(outfile)
    load(outfile, 'results', 'x0_inits', 'beta_inits', 'done')
else
    [results, done] = deal(struct());
    x0_inits = NaN(nseeds, system.K);
    beta_inits = NaN(nseeds, system.P);
end
for m = methods
    if ~isfield(results, m)
        results.(m).beta = NaN(nseeds, system.P);
        results.(m).init = NaN(nseeds, system.K);
        results.(m).time = NaN(nseeds, 2);                                  % [smoothing, EM iterations]
        results.(m).accuracy = NaN(nseeds, 1);
        results.(m).iterations = NaN(nseeds, 1);
        done.(m) = false(nseeds, 1);
    end
end


%% Simulate and estimate -----------------------------------------------------
generator = Generator(system, N=1, t=0:dt:10, error_std=noise, D_mult=eps, observed=system.K);

todo = false(nseeds, 1);
for m = methods, todo = todo | ~done.(m); end

if any(todo)                                                                % untimed warm-up (JIT, MEX loading) so the
    rng(0)                                                                  % first timed method is not penalized
    warmup = EGM(system, generator.generate(), TimePoints=0:dt:10, Sigma=.1, SamplesMC=10);
    evalc('warmup.estimate(system.k0'');');
end

for seed = find(todo)'
    fprintf('\n===== seed %d / %d =====\n', seed, nseeds)
    rng(seed)                                                               % same data and initializations for
    [data, ground_truth] = generator.generate();                            % all methods

    x0_init = exp(normrnd(0, error_sd, 1, system.K)) .* system.x0';         % randomized IC guess
    beta_init = exp(normrnd(0, error_sd, 1, system.P)) .* system.k0';       % randomized initial parameter estimate
    x0_inits(seed, :) = x0_init;
    beta_inits(seed, :) = beta_init;

    for m = methods(arrayfun(@(m) ~done.(m)(seed), methods))
        try
            estimator = EGM(system, data, InitialConditions=x0_init, TimePoints=0:dt:10, Sigma=.1, ...
                            SamplesMC=samples.(m));
            rng(seed)                                                       % reproducible Monte Carlo draws
            out = estimator.estimate(beta_init);

            results.(m).beta(seed, :) = out.beta;
            results.(m).init(seed, :) = out.init;
            results.(m).time(seed, :) = out.time;
            results.(m).accuracy(seed) = eucl_rel(system.k0, out.beta(:));
            results.(m).iterations(seed) = size(estimator.beta, 1) - 1;
            fprintf('%-6s beta %-22s rel. error %.3f  time %.2fs  (%d EM iterations)\n', m, ...
                    mat2str(out.beta, 3), results.(m).accuracy(seed), out.time(2), ...
                    results.(m).iterations(seed));
        catch ME
            disp(ME)                                                        % failures stay NaN
        end
        done.(m)(seed) = true;
    end

    save(outfile, 'results', 'x0_inits', 'beta_inits', 'done', 'system', ...
         'dt', 'noise', 'error_sd', 'nseeds', 'samples')
end


%% Summary -------------------------------------------------------------------
fprintf('\n%-6s %7s   %-24s %-24s %s\n', 'method', 'failed', ...
        'rel. error [5 50 95]%', 'time (s) [5 50 95]%', 'median EM iterations')
for m = methods
    acc = results.(m).accuracy;
    t = results.(m).time(:, 2);
    fprintf('%-6s %7d   %-24s %-24s %g\n', m, sum(isnan(acc)), ...
            mat2str(quantile(acc, [.05 .5 .95]), 3), mat2str(quantile(t, [.05 .5 .95]), 3), ...
            median(results.(m).iterations, 'omitnan'))
end
