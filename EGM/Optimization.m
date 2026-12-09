classdef Optimization < handle                                          % General optimization object

    properties (Constant)                                                   % initialize once for efficiency
        options_mpcActiveSet = struct('DataType', 'double', 'MaxIterations', 200, 'ConstraintTolerance', 1e-6, ...
                                      'UseHessianAsInput', true, 'IntegrityChecks', false);
        options_interiorpoint = optimoptions('fmincon', 'Display', 'off', 'StepTolerance', 1e-8, ...
                                             'FiniteDifferenceType', 'central');
        options_interiorpoint_hightol = optimoptions('fmincon', 'Display', 'off', 'StepTolerance', 1e-4, ...
                                                     'FiniteDifferenceType', 'central');
        options_initialization = optimoptions('fmincon', 'Display', 'off', 'StepTolerance', 1e-4, ...
                                              'MaxIterations', 50);
    end


    methods (Static)                                                    % GLS using quadratic programming for gradient matching
        function [opt, SS] = QPGLS(design, response, covariance, lb, ub, prior)
            if nargin < 6, prior = struct('mean', 0, 'prec', 0); end

            P = size(design, 2);                                            % number of parameters
            if nargin <= 4, lb = zeros(1, P); ub = Inf(1, P); end
            precision = tryinv(covariance);

            Y = flatten(response);
            X = design;
            H = X' * precision * X + prior.prec;                            % quadratic programming problem
            H = (H+H')/2;                                                   % force symmetry
            f = -X' * precision * Y - prior.prec * prior.mean;
            if any(f ~= real(f), 'all') || any(f ~= real(f))
                % disp(1)
            end

            A = kron([-1; 1], eye(length(lb)));                             % bounds to inequality constraints
            b = [-lb ub]';
            Aeq = zeros(0, length(lb));                                     % empty equality constraints
            beq = zeros(0, 1);                                              % solve using active-set algorithm
            try
                opt = mpcActiveSetSolver(H, f, A, b, Aeq, beq, false(2*length(lb), 1), Optimization.options_mpcActiveSet)';
            catch ME
                H = nearestSPD(H);                                          % retry if H is not SPD
                opt = mpcActiveSetSolver(H, f, A, b, Aeq, beq, false(2*length(lb), 1), Optimization.options_mpcActiveSet)';
            end

            SS = (Y - X*opt')' * precision * (Y - X*opt');
        end


        function opt = QP(Hq, fq, lb, ub, prior)                        % Minimize b'Hq b/2 - fq'b (+ prior) within bounds
            if nargin < 5, prior = struct('mean', 0, 'prec', 0); end        % (QPGLS with Hq = X'V^-1 X, fq = X'V^-1 Y;
                                                                            % used for the Monte Carlo E-step, eq. S41)
            H = Hq + prior.prec;
            H = (H+H')/2;
            f = -fq - prior.prec * prior.mean;

            A = kron([-1; 1], eye(length(lb)));
            b = [-lb ub]';
            Aeq = zeros(0, length(lb));
            beq = zeros(0, 1);
            try
                opt = mpcActiveSetSolver(H, f, A, b, Aeq, beq, false(2*length(lb), 1), Optimization.options_mpcActiveSet)';
            catch ME
                H = nearestSPD(H);
                opt = mpcActiveSetSolver(H, f, A, b, Aeq, beq, false(2*length(lb), 1), Optimization.options_mpcActiveSet)';
            end
        end


        function coef = noise_parameters(start, pred, measurements)     % Particular optimizer for noise variance parameters
            % Gaussian MLE of the variance model v = sigma2 + tau2*pred.^2 (sigma2, tau2 >= 0), i.e. minimize
            % sum(log(v) + r.^2./v) with r = measurements - pred. Fisher scoring for this model is iteratively
            % reweighted nonnegative least squares of r.^2 on [1 pred.^2] with weights 1./v.^2, whose fixed
            % points satisfy the KKT conditions of the MLE. A step-halving safeguard keeps the objective
            % decreasing. The objective is not convex, so besides start two interior points (equal additive
            % and multiplicative shares of the mean squared residual) are tried and the best optimum is kept.
            % (Replaces an fmincon call, which dominated the B-spline smoothing time and often stopped early.)
            assert(numel(start) == 2)
            ws = warning('off', 'MATLAB:nearlySingularMatrix');             % (callers may promote it to an error)
            ws2 = warning('off', 'MATLAB:singularMatrix');

            pred = flatten(pred);
            r2 = (flatten(measurements) - pred).^2;
            X = [ones(numel(pred), 1) pred.^2];
            L = @(p) sum(log(X*p) + r2 ./ (X*p));

            m = mean(r2) + eps;                                             % starting points
            starts = [max(reshape(start, [], 1), 0), [m/2; m/2/mean(X(:, 2))], [m/10; .9*m/mean(X(:, 2))]];
            coef = [m; 0];                                                  % fallback: additive noise only
            value = L(coef);
            for j = 1:size(starts, 2)
                if ~(L(starts(:, j)) < Inf), continue, end                  % skip infeasible starting points
                [coef_j, value_j] = Optimization.noise_irls(starts(:, j), X, r2, L);
                if value_j < value, coef = coef_j; value = value_j; end
            end
            coef = coef';

            warning(ws2)
            warning(ws)
        end


        function [coef, value] = noise_irls(coef, X, r2, L)             % Safeguarded Fisher scoring for noise_parameters
            value = L(coef);
            for iter = 1:500
                w = 1 ./ (X*coef);                                          % square roots of the weights 1/v^2
                step = Optimization.nnls2(X .* w, r2 .* w) - coef;
                s = 1;
                while s > 1e-10                                             % step halving until L decreases
                    value_new = L(coef + s*step);
                    if value_new <= value, break, end
                    s = s/2;
                end
                if ~(value_new <= value), break, end                        % no decrease possible: converged
                change = s * norm(step);
                coef = coef + s*step;
                value = value_new;
                if change <= 1e-10 * max(norm(coef), realmin), break, end
            end
        end


        function x = nnls2(A, b)                                        % Nonnegative least squares with two columns
            AtA = A' * A;                                                   % (exact: unconstrained solution if feasible,
            Atb = A' * b;                                                   % otherwise the better one-column solution)
            x = AtA \ Atb;
            if all(x >= 0) && all(isfinite(x)), return, end
            x1 = [max(Atb(1) / AtA(1, 1), 0); 0];
            x2 = [0; max(Atb(2) / AtA(2, 2), 0)];
            if ~isfinite(x2(2)), x = x1; return, end
            if ~isfinite(x1(1)), x = x2; return, end
            if norm(A*x1 - b) <= norm(A*x2 - b), x = x1; else, x = x2; end
        end

                                                                         % (Multistarted) numerical least squares
        function [beta, value] = least_squares(SS, lb, ub, nstart, init, ~) % (in particular for trajectory matching)
            ws = warning('off', 'MATLAB:nearlySingularMatrix');

            options = Optimization.options_interiorpoint;                   % switch multistarts and options
            if nargin == 5 && ~isempty(init)
                nstart = 1;
            elseif nargin < 5
                options = Optimization.options_initialization;
            end

            if nargin == 6, options = Optimization.options_initialization; end

            value = Inf;
            for start = 1:nstart
                if nargin >= 5 && ~isempty(init)                            % switch initial point
                    loginit = log(init);
                else                                                        % uniformly sample in log parameter space
                    loginit = rand(1, numel(lb)) .* (log(ub) - log(lb)) + log(lb);
                end

                [opt_new, value_new] = fmincon(@(logbeta) SS(exp(logbeta)), loginit, [], [], [], [], ...
                                               log(lb), log(ub), [], options);
                if value_new < value, value = value_new; opt = opt_new; end
            end
            beta = exp(opt);                                                % transform back to normal scale

            warning(ws)
        end
    end
end


