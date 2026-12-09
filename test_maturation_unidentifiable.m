%% Setup system ------------------------------------------------------------
% Unidentifiable test: two-step maturation of a fluorescent protein (dark D1 ->
% dark D2 -> fluorescent F) with unequal maturation rates km1 and km2. Only F is
% observed, some dark protein D1 is present initially (D1(0) unknown and scanned
% by EGM / estimated by TM), and D2(0) = F(0) = 0. F depends on the maturation
% rates only through the symmetric transfer function
%     km1*km2 / ((s + km1 + kdil) * (s + km2 + kdil)),
% so km1 and km2 are not separately identifiable (swapping them gives the same
% fit, and nearby pairs fit almost equally well), while the production rate kp
% remains identifiable. mRNA kinetics (kr, kdr) and dilution (kdil) are fixed.
clearvars
                                                                            % generate ODE system object
system = System('model_maturation.txt', 'auxiliary_maturation.txt', FixedParameters=["kr" "kdr" "kdil"]);
save('system_maturation_unidentifiable.mat', 'system')
load('system_maturation_unidentifiable.mat')

beta_true = [.025 .08 .03];                                                 % true kp, km1, km2 (unequal rates)
x0_true = system.x0';                                                       % true ICs: D1(0) = .2, D2(0) = F(0) = 0
                                                                            % setup generator (multiplicative noise)
generator = Generator(system, N=1, t=0:5:200, error_std=.025, D_mult=eps, observed=3, b=beta_true);

nseeds = 100;                                                               % number of repetitions
error_sds = [.25 .5 1];                                                     % parameter initialization variabilities
nerr = length(error_sds);
[estimates_EGM, estimates_TM] = deal(zeros(nseeds, system.P, nerr));        % allocate parameter estimates, ICs,
[ICs_EGM, ICs_TM] = deal(zeros(nseeds, system.K, nerr));                    % computation times, and model fits
[times_EGM, times_TM] = deal(zeros(nseeds, 2, nerr));
[fits_EGM, fits_TM] = deal(zeros(nseeds, nerr));

lb = [.1*beta_true(1) .005 .005];                                           % equal bounds for km1 and km2, so that
ub = [10*beta_true(1) .5 .5];                                               % swapped solutions are equally admissible

for error_idx = 1:nerr
    for seed = 1:nseeds
        rng(seed)
        [data, ground_truth] = generator.generate();                        % generate data
        fitted_rows = 2:size(data.traces, 1);                               % (F(0) = 0: omit t = 0 from relative fits)

                                                                            % setup estimator
        estimator = EGM(system, data, InitialConditions=x0_true+eps, LB=lb, UB=ub);

        error = exp(normrnd(0, error_sds(error_idx), 1, system.P));         % perturbed initial parameter estimate
        beta_init = error .* beta_true %#ok<NOPTS>

        try
            disp('EGM')
            out1 = estimator.estimate(beta_init);                           % estimate using EGM

            estimates_EGM(seed, :, error_idx) = out1.beta;                  % store parameter estimates and ICs
            ICs_EGM(seed, :, error_idx) = out1.init;
            times_EGM(seed, :, error_idx) = out1.time;                      % store computation times
            discrepancies_EGM = (data.traces - out1.fitted(:, data.observed));% store model fits
            fits_EGM(seed, error_idx) = mean(discrepancies_EGM(fitted_rows, :).^2 ./ ...
                                                ground_truth.original(fitted_rows, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_EGM(seed, :, error_idx) = 99*ones(1, system.P);
            times_EGM(seed, :, error_idx) = [99 99];
            fits_EGM(seed, error_idx) = 99;
            ICs_EGM(seed, :, error_idx) = 99*ones(1, system.K);
        end

        try
            disp('TM')
            out2 = estimator.estimate_TM(beta_init, x0_true+eps);           % estimate using TM

            estimates_TM(seed, :, error_idx) = out2.beta;
            ICs_TM(seed, :, error_idx) = out2.init;
            times_TM(seed, :, error_idx) = out2.time;
            discrepancies_TM = (data.traces - out2.fitted(:, data.observed));
            fits_TM(seed, error_idx) = mean(discrepancies_TM(fitted_rows, :).^2 ./ ...
                                                ground_truth.original(fitted_rows, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_TM(seed, :, error_idx) = 99*ones(1, system.P);
            times_TM(seed, :, error_idx) = [99 99];
            fits_TM(seed, error_idx) = 99;
            ICs_TM(seed, :, error_idx) = 99*ones(1, system.K);
        end
    end
end

save('simulation/test_maturation_unidentifiable.mat')                       % store results
