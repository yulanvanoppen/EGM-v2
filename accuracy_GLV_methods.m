%% Setup ---------------------------------------------------------------------
% Computing time and accuracy of EGM, trajectory matching (TM) and generalized
% profiling (PC: Ramsay et al. 2007; GP: Simpson et al. tutorial) on the
% generalized Lotka-Volterra system, for one sampling/noise setting of
% accuracy_GLV.m, 10 seeds, and randomized initial conditions and initial
% parameter estimates as in test_ERK_MAPK.m (log-normal, sd 0.25).
%
% Results are saved after every seed; rerunning resumes where it stopped.
clearvars

system = System('model_GLV.txt', 'auxiliary_GLV.txt', FixedParameters = ["r"]);

dt = .5;                                                                    % sampling interval (accuracy_GLV: .25 .5 1)
noise = .02;                                                                % noise level (accuracy_GLV: .005 .02 .05 .1)
error_sd = .25;                                                             % initialization variability
nseeds = 100;

methods = ["EGM" "TM" "PC" "GP"];                                           % PC: generalized profiling (Ramsay et al. 2007)
                                                                            % GP: generalized profiling (Simpson et al. tutorial)
outfile = sprintf('simulation/accuracy_GLV_methods_dt%g_noise%g_100_1E4.mat', dt, noise);


%% Allocate (or resume) ------------------------------------------------------
% Progress is tracked per method, so a method added to the list later is run
% for all seeds without redoing the others (data and initializations are
% regenerated identically from rng(seed)).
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
        results.(m).time = NaN(nseeds, 2);
        results.(m).accuracy = NaN(nseeds, 1);
        done.(m) = false(nseeds, 1);
    end
end


%% Simulate and estimate -----------------------------------------------------
generator = Generator(system, N=1, t=0:dt:10, error_std=noise, D_mult=eps, observed=system.K);

todo = false(nseeds, 1);
for m = methods, todo = todo | ~done.(m); end

for seed = find(todo)'
    fprintf('\n===== seed %d / %d =====\n', seed, nseeds)
    rng(seed)                                                               % same data and initializations for
    [data, ground_truth] = generator.generate();                            % all methods

    x0_init = exp(normrnd(0, error_sd, 1, system.K)) .* system.x0';         % randomized IC guess
    beta_init = exp(normrnd(0, error_sd, 1, system.P)) .* system.k0';       % randomized initial parameter estimate
    x0_inits(seed, :) = x0_init;
    beta_inits(seed, :) = beta_init;

    estimator = EGM(system, data, InitialConditions=x0_init, TimePoints=0:dt:10, Sigma=.1);

    for m = methods(arrayfun(@(m) ~done.(m)(seed), methods))
        try
            switch m
                case "EGM", out = estimator.estimate(beta_init);
                case "TM",  out = estimator.estimate_TM(beta_init, x0_init);
                case "PC",  out = estimator.estimate_PC(beta_init, x0_init);
                case "GP",  out = estimator.estimate_GP(beta_init, x0_init);
            end
            results.(m).beta(seed, :) = out.beta;
            results.(m).init(seed, :) = out.init;
            results.(m).time(seed, :) = out.time;
            results.(m).accuracy(seed) = eucl_rel(system.k0, out.beta(:));
            fprintf('%-5s beta %-22s rel. error %.3f  time %.1fs\n', m, ...
                    mat2str(out.beta, 3), results.(m).accuracy(seed), out.time(2));
        catch ME
            disp(ME)                                                        % failures stay NaN
        end
        done.(m)(seed) = true;
    end

    save(outfile, 'results', 'x0_inits', 'beta_inits', 'done', 'system', ...
         'dt', 'noise', 'error_sd', 'nseeds')
end


%% Summary -------------------------------------------------------------------
fprintf('\n%-5s %8s %22s %22s\n', 'method', 'failed', ...
        'rel. error [5 50 95]%', 'time (s) [5 50 95]%')
for m = methods
    acc = results.(m).accuracy;
    t = results.(m).time(:, 2);
    fprintf('%-6s %7d   %-22s %-22s\n', m, sum(isnan(acc)), ...
            mat2str(quantile(acc, [.05 .5 .95]), 3), mat2str(quantile(t, [.05 .5 .95]), 3))
end
