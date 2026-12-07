%% Setup system ------------------------------------------------------------
clearvars
                                                                            % generate ODE system object
% system = System('model_TCS.txt', 'auxiliary_TCS.txt', FixedParameters=["k1" "k3" "k5" "k7"])
system = System('model_TCS.txt', 'auxiliary_TCS.txt', FixedParameters=["k2" "k3" "k6" "k8"]);
save('system_TCS.mat', 'system')
load('system_TCS.mat')
                                                                            % setup generator
generator = Generator(system, N=1, t=[0 1 3 5:5:50], error_std=.05, D_mult=eps, observed=[3 5:6]);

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
        estimator = EGM(system, data, Knots=[0 3 25], InitialConditions=[0 0 .2 2.5 0 0]+eps, ...
                        LB=.1*system.k0', UB=10*system.k0', ...                     % wider bounds
                        Prior=struct('mean', [1 1 1 1E-8], 'prec', diag([0 0 0 25])));  % prior to prevent unbounded k7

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
            out2 = estimator.estimate_TM(beta_init, [0 0 .2 2.5 0 0]+eps);  % estimate using TM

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

        % if 1
        %     % close all
        %     figure
        %     tiledlayout(1, 3)
        %     for obs = 1:3
        %         nexttile
        %         hold on
        %         plot(data.t, data.traces(:, obs), 'o')
        %         plot(out1.t_fine, out1.fitted_fine(:, data.observed(obs)), 'k--')
        %         plot(out2.t_fine, out2.fitted_fine(:, data.observed(obs)), 'k:')
        %     end
        % 
        %     beta_true_EGM_TM = [system.k0'; out1.beta; out2.beta]
        %     disp(1)
        % end
    end
end

save('simulation/test_TCS.mat')                                     % store results


