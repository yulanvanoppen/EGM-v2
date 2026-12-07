%% Setup system ------------------------------------------------------------
clearvars
                                                                            % generate ODE system object
system = System('model_repressilator.txt', 'auxiliary_repressilator.txt', ...
                 FixedParameters=["DNAT" "kf" "Kd" "m1" "p1"]);
save('system_repressilator.mat', 'system')
load('system_repressilator.mat')
                                                                            % setup generator
generator = Generator(system, N=1, t=0:5:100, error_std=.05, D_mult=eps, observed=1:3);

nseeds = 100;                                                               % number of repetitions
error_sds = [.25 .5 1];                                                     % parameter initialization variabilities
nerr = length(error_sds);
[estimates_EGM, estimates_TM] = deal(zeros(nseeds, system.P, nerr));        % allocate parameter estimates, ICs,
[ICs_EGM, ICs_TM] = deal(zeros(nseeds, system.K, nerr));                    % computation times, and model fits
[times_EGM, times_TM] = deal(zeros(nseeds, 2, nerr));
[fits_EGM, fits_TM] = deal(zeros(nseeds, nerr));

for error_idx = 1:nerr
    for seed = 1:nseeds
        rng(seed)
        [data, ground_truth] = generator.generate();                        % generate data

                                                                            % setup estimator
        estimator = EGM(system, data, Knots=10:10:90, InitialConditions=[10 20 30 .9 .9 .9 .2 .2 .2]);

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
                                                ground_truth.original(:, data.observed), 'all');
        catch ME
            % disp(ME)                                                      % catch any errors, record failure
            estimates_EGM(seed, :, error_idx) = 99*ones(size(system.k0'));
            times_EGM(seed, :, error_idx) = [99 99];
            fits_EGM(seed, error_idx) = 99;
            ICs_EGM(seed, :, error_idx) = 99*ones(size(system.x0'));
        end

        try
            disp('TM')
            out2 = estimator.estimate_TM(beta_init, [10 20 30 .9 .9 .9 .2 .2 .2]);  % estimate using TM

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

save('simulation/test_repressilator.mat')                                     % store results
