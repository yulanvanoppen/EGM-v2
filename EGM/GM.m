classdef GM < handle                                                    % Gradient matching estimator
    properties (SetAccess = private)
        data                                                                % general data and output container
        system                                                              
        settings                                                            % hyperparameters and user input
        
        T                                                                   % number of data time points
        T_gm                                                                % number of first stage time points
        T_fine                                                              % number of time points for smooth plots
        L                                                                   % system dimension
        
        B
        dB
        
        C
        
        smoothed_filtered
        dsmoothed_dfiltered
        
        observed
        hidden

        b
        g
        fdiff
        variances_XdX
    end
    
    
    methods
        function obj = GM(system, data, settings)                       % Constructor
            obj.data = data;                                                % store data, ODE system, and hyperparameters
            obj.system = system;                                            
            obj.settings = settings;
            [obj.T, obj.L] = size(obj.data.traces);                         % extract trajectory dimensions
            obj.T_gm = length(settings.t_gm);
            
            obj.B = blkdiag(obj.data.basis{:});
            obj.dB = blkdiag(obj.data.dbasis{:});
            
            obj.C = zeros(obj.L, obj.system.K);
            obj.C(:, obj.data.observed) = eye(obj.L);
            
            obj.smoothed_filtered = zeros(obj.T, obj.system.K);
            obj.dsmoothed_dfiltered = zeros(obj.T, obj.system.K);
            obj.smoothed_filtered(:, data.observed) = data.smoothed;
            obj.dsmoothed_dfiltered(:, data.observed) = data.dsmoothed;
            
            obj.observed = data.observed;
            obj.hidden = 1:obj.system.K;
            obj.hidden = obj.hidden(~ismember(1:obj.system.K, obj.observed));

            order = 3; framelen = 7;
            [obj.b, obj.g] = sgolay(order, framelen);

            [~, g5] = sgolay(order, 5);
            [~, g3] = sgolay(order-2, 3);

            t = data.t;
            dt = [t(2)-t(1), (t(3:end) - t(1:end-2))/2, t(end)-t(end-1)];
            diagonals = repmat(obj.g(:, 2)', obj.T, 1);
            obj.fdiff = spdiags(diagonals, -(framelen-1)/2:(framelen-1)/2, obj.T, obj.T);

            obj.fdiff([1:3 end-2:end], :) = 0;

            obj.fdiff(3, 1:5) = g5(:, 2)';
            obj.fdiff(end-2, end-4:end) = g5(:, 2)';

            obj.fdiff(2, 1:3) = g3(:, 2)';
            obj.fdiff(end-1, end-2:end) = g3(:, 2)';

            obj.fdiff(1, 1:2) = [-1 1];
            obj.fdiff(end, end-1:end) = [-1 1];

            obj.fdiff = obj.fdiff ./ dt';
        end
        
        
        function [beta, SS, precision] = estimate(obj, beta, filtered)
            t = obj.data.t;
            
            filtered_dxbar = obj.fdiff * filtered.xbar';

            obj.smoothed_filtered(:, obj.hidden) = filtered.xbar(obj.hidden, :)';
            obj.dsmoothed_dfiltered(:, obj.hidden) = filtered_dxbar(:, obj.hidden);

            G_smoothed_filtered = obj.system.g(obj.smoothed_filtered(2:end-1, :), t(2:end-1));
            H_smoothed_filtered = obj.system.h(obj.smoothed_filtered(2:end-1, :), t(2:end-1));

            design = G_smoothed_filtered;
            const = H_smoothed_filtered;
            response = obj.dsmoothed_dfiltered(2:end-1, :) - const;

            V = obj.covariances(beta, filtered);

            [beta, SS] = Optimization.QPGLS(design, response, V, ...        % (V is SPD already, see residual_covariance)
                                            obj.settings.lb, obj.settings.ub, obj.settings.prior);

            precision = eye(obj.system.P);
            % precision = obj.uncertainties(V);
        end
        
        
        function [beta, SS, precision] = estimate_MC(obj, beta, filtered, Z)
            % Gradient matching step with a Monte Carlo E-step (section S6, eqs. S39-S41):
            % the expected generalized sum of squares is averaged over M trajectories of the
            % hidden states drawn from the EKS distribution N(xbar_H, Var xbar_H), with hidden
            % derivatives (D x I) X_i^H from the Savitzky-Golay map and V(X_i^H) per sample.
            % Z holds fixed standard normal draws (common random numbers across EM
            % iterations), so the M-step objective changes only through beta and the EKS.
            t = obj.data.t;
            M = size(Z, 2);
            nH = numel(obj.hidden);

            filtered_dxbar = obj.fdiff * filtered.xbar';                    % plug-in values kept for uncertainties()
            obj.smoothed_filtered(:, obj.hidden) = filtered.xbar(obj.hidden, :)';
            obj.dsmoothed_dfiltered(:, obj.hidden) = filtered_dxbar(:, obj.hidden);

            ind_hid = flatten((1:obj.T)' + obj.T*(obj.hidden-1));           % hidden states, state-major (as in covar)
            Sigma_H = filtered.covar(ind_hid, ind_hid);                     % EKS covariance of hidden states (S37)
            [U, S] = eig((Sigma_H + Sigma_H')/2);
            R = U .* sqrt(max(diag(S), 0))';                                % R*R' = Var xbar_H (PSD-safe square root)
            mean_H = flatten(filtered.xbar(obj.hidden, :)');

            obj.state_covariances(filtered);                                % Var[X, dX] does not depend on the sample

            Hq = zeros(obj.system.P);                                       % accumulate S41: mean of G'V^-1 G and
            fq = zeros(obj.system.P, 1);                                    % G'V^-1 (dX - H), and of r'V^-1 r for SS
            rr = 0;
            for i = 1:M
                X_H = reshape(mean_H + R*Z(:, i), obj.T, nH);               % sampled hidden trajectories
                [G, r, X] = obj.sample_terms(X_H, t);
                if ~(all(isfinite(G), 'all') && all(isfinite(r)) && isreal(G) && isreal(r))
                    X_H = max(X_H, 0);                                      % rhs undefined for negative states:
                    [G, r, X] = obj.sample_terms(X_H, t);                   % truncate this sample at zero
                end
                Vinv = tryinv(obj.residual_covariance(beta, X));            % V(X_i^H) via the delta method (12)
                Hq = Hq + G' * Vinv * G / M;
                fq = fq + G' * Vinv * r / M;
                rr = rr + r' * Vinv * r / M;
            end

            beta = Optimization.QP(Hq, fq, obj.settings.lb, obj.settings.ub, obj.settings.prior);
            SS = rr - 2*beta*fq + beta*Hq*beta';                            % Monte Carlo expected GSS at beta

            precision = eye(obj.system.P);
        end


        function [G, r, X] = sample_terms(obj, X_H, t)                  % Design matrix and response for one sample
            X = obj.smoothed_filtered;
            dX = obj.dsmoothed_dfiltered;
            X(:, obj.hidden) = X_H;
            dX(:, obj.hidden) = obj.fdiff * X_H;                            % SG derivatives of the sample (S13)
            G = obj.system.g(X(2:end-1, :), t(2:end-1));
            r = flatten(dX(2:end-1, :) - obj.system.h(X(2:end-1, :), t(2:end-1)));
        end


        function variances = covariances(obj, beta, filtered)
            obj.state_covariances(filtered);
            variances = obj.residual_covariance(beta, obj.smoothed_filtered);
        end


        function state_covariances(obj, filtered)                       % Var[X, dX] of all state and gradient estimates
            K = obj.system.K;
            KT = K*obj.T;
            LT = obj.L*obj.T;
            LT_data = obj.L*obj.data.T_data;

            ind_hid = flatten((1:obj.T)'+(obj.T*(obj.hidden-1)));           % hidden/observed state/time indices
            ind_obs = flatten((1:obj.T)'+(obj.T*(obj.observed-1)));

            fdiff_cell = cell(1, K);
            [fdiff_cell{:}] = deal(obj.fdiff);
            fdiff_full = blkdiag(fdiff_cell{:});

            delta_X_dX_y = [eye(KT)       zeros(KT, LT_data);
                            fdiff_full    zeros(KT, LT_data);
                            zeros(LT_data, KT)  eye(LT_data)];

            covar = delta_X_dX_y * filtered.covar * delta_X_dX_y';


            lincomb_data = blkdiag(obj.data.lincomb_data{:});
            
            delta_X_dX = zeros(2*KT, 2*KT+LT_data);
            delta_X_dX(ind_hid, ind_hid) = eye(KT-LT);
            delta_X_dX(ind_obs, end-LT_data+1:end) = obj.B * lincomb_data;
            delta_X_dX(ind_hid+KT, ind_hid+KT) = eye(KT-LT);
            delta_X_dX(ind_obs+KT, end-LT_data+1:end) = obj.dB * lincomb_data;

            obj.variances_XdX = delta_X_dX * covar * delta_X_dX';
        end


        function variances = residual_covariance(obj, beta, X)          % Delta-method Var(Delta) (12) at states X
            K = obj.system.K;
            KT = K*obj.T;

            indices_t = 2:obj.T-1;                                          % time indices without interval ends
            indices_tk = reshape(indices_t' + obj.T*(0:K-1), 1, []);        % across states
            indices_2tk = reshape(indices_tk' + [0 KT], 1, []);             % across state and gradient components

            dRHS_mixed = obj.system.df(X, obj.data.t, beta);

            dRHS = zeros(KT);                                               % variance of X, dX, AND dX - G(X)beta - H(X)
            for j = 1:obj.T
                dRHS(j + obj.T*(0:K-1), j + obj.T*(0:K-1)) = dRHS_mixed(j + obj.T*(0:K-1), :);
            end
            delta_residuals = [-dRHS eye(KT)];

            V = delta_residuals(indices_tk, indices_2tk) * obj.variances_XdX(indices_2tk, indices_2tk) ...
                                                         * delta_residuals(indices_tk, indices_2tk)';

            regulator = max(1e-12, max(abs(X) / 1e6, [], 1));
            regulator = reshape(repmat(regulator, obj.T-2, 1), 1, []);
            variances = nearestSPD(V + diag(regulator));
        end


        function covar = uncertainties(obj, V)                          % Parameter uncertainties
            K = obj.system.K;                                               % abbreviate
            KT = K*obj.T;
            
            indices_t = 2:obj.T-1;                                          % time indices without interval ends
            indices_tk = reshape(indices_t' + obj.T*(0:K-1), 1, []);        % across states
            indices_2tk = reshape(indices_tk' + [0 KT], 1, []);             % across state and gradient components

            g_all = obj.system.g(obj.smoothed_filtered, obj.data.t);        % compute g(.), h(.), and their Jacobians for each cell
            dg_all = obj.system.dg(obj.smoothed_filtered, obj.data.t);
            h_all = obj.system.h(obj.smoothed_filtered, obj.data.t);
            dh_all = obj.system.dh(obj.smoothed_filtered, obj.data.t);

            dX = flatten(obj.dsmoothed_dfiltered(indices_t, :));            % left-hand side
            H = flatten(h_all(indices_t, :));                               % constant part wrt parameters
            G = g_all(indices_tk, :);                                       % linear part wrt parameters
            
            Vinv = tryinv(V);                                               % inverse residual covariance matrix estimate
            
            Th = G' * Vinv * G;                                             % construct d[beta]/d[dX] and d[beta]/d[X]
            Thinv = tryinv(Th);                                             % cf. section S6 of https://doi.org/10.1093/bioinformatics/btaf154
            dbeta_ddX = Thinv * G' * Vinv;                                  % partial with respect to dX

            Xi = G' * Vinv * (dX - H);
            Thinv_Xi = Thinv * Xi;
            Pi = zeros(obj.system.P, obj.T, K);
            Psi = zeros(obj.system.P, obj.T, K);
            for k = 1:K
                for j = 2:obj.T-1
                    dg_dxk = dg_all(:, :, j, k);
                    Vinv_j = Vinv(j-1 + (obj.T-2)*(0:K-1), :);

                    Pi(:, j, k) = (dg_dxk' * Vinv_j * G + G' * Vinv_j' * dg_dxk) * Thinv_Xi;
                    Psi(:, j, k) = dg_dxk' * Vinv_j * (dX-H) - G' * Vinv_j' * dh_all(j + obj.T*(0:K-1), k);
                end
            end                                                             % partial with respect to X
            dbeta_dX = Thinv * reshape(Psi(:, indices_t, :) - Pi(:, indices_t, :), obj.system.P, []);
            
                                                                            % delta method approximation
            covar = [dbeta_dX dbeta_ddX] * obj.variances_XdX(indices_2tk, indices_2tk) * [dbeta_dX dbeta_ddX]';
        end
    end
end