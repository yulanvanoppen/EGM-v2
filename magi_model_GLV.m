function model = magi_model_GLV()
%MAGI_MODEL_GLV Hand-written, vectorized MAGI callbacks for model_GLV.txt
%with r = 1 fixed and theta = [k1 k2], in the layout of the authors'
%examples (github.com/wongswk/magi, MATLABmagi/models):
%    fOde(theta, x, t)        n-by-3
%    fOdeDx(theta, x, t)      n-by-3-by-3, (:,j,i) = df_i/dx_j
%    fOdeDtheta(theta, x, t)  n-by-2-by-3, (:,q,i) = df_i/dtheta_q
%MAGI evaluates these at every leapfrog step; closed forms are about twice
%as fast as the generic System adapter in MAGI.m. Pass the result as
%settings.model to EGM.estimate_MAGI.
%
%    dX1/dt = X1 (1 - k1 X1 - k2 X3)
%    dX2/dt = X2 (1 - k1 X2 - k2 X1)
%    dX3/dt = X3 (1 - X3 - 2 X2)

    model.fOde = @fOde;
    model.fOdeDx = @fOdeDx;
    model.fOdeDtheta = @fOdeDtheta;
end


function f = fOde(theta, x, ~)
    k1 = theta(1); k2 = theta(2);
    x1 = x(:, 1); x2 = x(:, 2); x3 = x(:, 3);
    f = [x1 .* (1 - k1*x1 - k2*x3), ...
         x2 .* (1 - k1*x2 - k2*x1), ...
         x3 .* (1 - x3 - 2*x2)];
end


function d = fOdeDx(theta, x, ~)
    k1 = theta(1); k2 = theta(2);
    x1 = x(:, 1); x2 = x(:, 2); x3 = x(:, 3);
    d = zeros(size(x, 1), 3, 3);
    d(:, 1, 1) = 1 - 2*k1*x1 - k2*x3;   d(:, 3, 1) = -k2*x1;
    d(:, 1, 2) = -k2*x2;                d(:, 2, 2) = 1 - 2*k1*x2 - k2*x1;
    d(:, 2, 3) = -2*x3;                 d(:, 3, 3) = 1 - 2*x3 - 2*x2;
end


function d = fOdeDtheta(~, x, ~)
    x1 = x(:, 1); x2 = x(:, 2); x3 = x(:, 3);
    d = zeros(size(x, 1), 2, 3);
    d(:, 1, 1) = -x1.^2;   d(:, 2, 1) = -x1.*x3;
    d(:, 1, 2) = -x2.^2;   d(:, 2, 2) = -x1.*x2;
end
