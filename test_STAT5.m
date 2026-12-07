%% Setup system ------------------------------------------------------------
clearvars
                                                                            % generate ODE system object
system = System('model_STAT5.txt', 'auxiliary_STAT5.txt', ...
                FixedParameters=["tauinv" "k2"]);
save('system_STAT5.mat', 'system')
load('system_STAT5.mat')

ty = readmatrix('STAT5-data.csv');                                          % retrieve experimental observation times
t = ty(:, 1)';
                                                                            % setup generator
generator = Generator(system, N=1, t=t, error_std=.02, D_mult=eps, observed=1:2);

nseeds = 100;                                                               % number of repetitions
error_sds = [.25 .5 1];                                                     % parameter initialization variabilities
nerr = length(error_sds);
[estimates_EGM, estimates_TM] = deal(zeros(nseeds, system.P, nerr));        % allocate parameter estimates, ICs,
[ICs_EGM, ICs_TM] = deal(zeros(nseeds, system.K, nerr));                    % computation times, and model fits
[times_EGM, times_TM] = deal(zeros(nseeds, 2, nerr));
[fits_EGM, fits_TM] = deal(zeros(nseeds, nerr));
[SS_EGM, SS_TM] = deal(zeros(nseeds, nerr));                                % sums of squares and generalized sums of squares
[GSS_EGM, GSS_TM] = deal(zeros(nseeds, nerr));

for error_idx = 1:nerr
    for seed = 1:nseeds
        rng(seed)
        [data, ground_truth] = generator.generate();                        % generate data
        data.t = data.t(2:end);                                             % omit first data point
        data.traces = data.traces(2:end, :);
        data.T = data.T-1;
                                                                            % setup estimator
        estimator = EGM(system, data, Knots={[12 18 30 40], [6 10 14 18 25 40]}, ... % different knots per state
                        InitialConditions=[1 .1 .01 .001 0 0 0]+1E-8, Sigma=.001, ...   % crude IC guess
                        LB=.1*system.k0', UB=10*system.k0', ...                         % wider bounds
                        Prior=struct('mean', [1 1 1], 'prec', diag([0 0 0])));  % prior to prevent unbounded k2

        error = exp(normrnd(0, error_sds(error_idx), 1, system.P));         % perturbed initial parameter estimate
        beta_init = error .* system.k0' %#ok<NOPTS>

        out1 = [];
        try
            disp('EGM')
            out1 = estimator.estimate(beta_init);                           % estimate using EGM

            estimates_EGM(seed, :, error_idx) = out1.beta;                  % store parameter estimates and ICs
            ICs_EGM(seed, :, error_idx) = out1.init;
            times_EGM(seed, :, error_idx) = out1.time;                      % store computation times
            discrepancies_EGM = (data.traces - out1.fitted(:, data.observed));% store model fits
            fits_EGM(seed, error_idx) = mean(discrepancies_EGM.^2 ./ ...
                                                ground_truth.original(2:end, data.observed), 'all');
            SS_EGM(seed, error_idx) = sum_of_squares(out1.beta, data, ground_truth, system);
            GSS_EGM(seed, error_idx) = GSS(out1.beta, data, system, estimator, out1.filtered);
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_EGM(seed, :, error_idx) = 99*ones(size(system.k0'));
            times_EGM(seed, :, error_idx) = [99 99];
            fits_EGM(seed, error_idx) = 99;
            ICs_EGM(seed, :, error_idx) = 99*ones(size(system.x0'));
            [SS_EGM(seed, error_idx), GSS_EGM(seed, error_idx)] = deal(99);
        end

        try
            disp('TM')
            out2 = estimator.estimate_TM(beta_init, [1 .1 .01 .001 0 0 0]+1E-8);  % estimate using TM

            estimates_TM(seed, :, error_idx) = out2.beta;
            ICs_TM(seed, :, error_idx) = out2.init;
            times_TM(seed, :, error_idx) = out2.time;
            discrepancies_TM = (data.traces - out2.fitted(:, data.observed));
            fits_TM(seed, error_idx) = mean(discrepancies_TM.^2 ./ ...
                                                ground_truth.original(2:end, data.observed), 'all');
            SS_TM(seed, error_idx) = sum_of_squares(out2.beta, data, ground_truth, system);
            if isempty(out1), GSS_TM(seed, error_idx) = 99; else                     % GSS uses the EGM-filtered states
                GSS_TM(seed, error_idx) = GSS(out2.beta, data, system, estimator, out1.filtered); end
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_TM(seed, :, error_idx) = 99*ones(size(system.k0'));
            times_TM(seed, :, error_idx) = [99 99];
            fits_TM(seed, error_idx) = 99;
            ICs_TM(seed, :, error_idx) = 99*ones(size(system.x0'));
            [SS_TM(seed, error_idx), GSS_TM(seed, error_idx)] = deal(99);
        end
    end
end

save('simulation/test_STAT5_new2.mat')                                     % store results
