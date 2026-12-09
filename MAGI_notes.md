# MAGI in the method comparison: installation, interface and settings

MAGI (Yang, Wong & Kou 2021, PNAS 118(15), e2020397118) is not reimplemented here. EGM calls
the authors' compiled sampler through their MATLAB interface; `EGM/MAGI.m` only translates the
EGM system and data into MagiSolver's input format and maps the output back.

## 1. Installation (Windows 11, MATLAB R2023b)

**Source:** github.com/wongswk/magi, commit `ac05219` ("JSS revision replication materials").
The setup uses the MATLAB interface (`MATLABmagi/`) with the authors' prebuilt Windows binaries
(`MATLABmagi/windows/`: `libcmagi.dll`, `solveMagi.mexw64`, `libgcc_s_seh_64-1.dll`,
`libgfortran_64-3.dll`). Install location: `C:\Users\yulan\magi-clean`.

**Documented in the README:** `libblas.dll` and `liblapack.dll` from LAPACK for Windows
(icl.cs.utk.edu/lapack-for-windows, x64 DLLs, version 3.7.0).

**Needed but not documented:** four more runtime DLLs, none of them shipped with the repository.

| DLL | Imported by |
|---|---|
| `libgcc_s_seh-1.dll` | `libcmagi.dll`, `libgfortran_64-3.dll`, `libstdc++-6.dll` |
| `libstdc++-6.dll` | `libcmagi.dll` |
| `libwinpthread-1.dll` | `libcmagi.dll`, `libgfortran_64-3.dll`, `libgcc_s_seh_64-1.dll` |
| `libquadmath-0.dll` | `libgfortran_64-3.dll` |

- **Where they came from:** all four were taken from MinGW-w64 GCC 6.3.0
  (x86_64-posix-seh, rev2). That is the toolchain the README recommends, and the one
  `libcmagi.dll` was built with (its embedded compiler string says so). The two runtime DLLs the
  repository does ship are byte-identical, renamed copies of this toolchain's
  `libgcc_s_seh-1.dll` and `libgfortran-3.dll`.
- **Where to put them:** next to `solveMagi.mexw64`.
  - If any is missing, MATLAB reports "The specified module could not be found".
  - If a copy exists elsewhere on the system PATH, Windows silently loads that one instead. On
    the test machine that was GCC 11.2 (MinGW) or GCC 12.2 (Git), which gives a mix of runtime
    versions.
  - With all six DLLs in the folder, every MAGI dependency loads from the install folder. This
    was verified on the modules list of a running MATLAB process.

## 2. Interface issues found (not in the documentation)

1. **θ must be a column vector.** `solveMagi` converts `control.theta` to an Armadillo column
   vector. A 1×p row vector raises "Mat::init(): requested size is not compatible with column
   vector layout", which crashes MATLAB.
2. **C++ exceptions end MATLAB.** Errors thrown inside `libcmagi` are not converted to MATLAB
   errors, so `try/catch` cannot intercept them. Example: "smoothing component positive
   definiteness violated, consider increase band size". With the default band size of 20 this
   happened on the TCS system; band size 40 avoided it in all runs.
   - `accuracy_GLV_methods.m` therefore records a MAGI attempt before calling MAGI. After a
     crash, a rerun counts that seed as a MAGI failure and continues.
3. **The step size adapts only during burn-in.**
   - **Mechanism:** the initial leapfrog step is `stepSizeFactor/nstepsHmc` (1/200 by default).
     During burn-in it shrinks by 0.5% per iteration while acceptance is below 60%, and grows by
     0.5% per iteration while acceptance is above 90% (`Sampler.cpp`).
   - **Short runs fail:** with 1000 iterations, burn-in allows at most a 12-fold reduction. On
     GLV that was not enough: every proposal was rejected (all posterior samples identical). The
     reported "posterior mean" was then simply the end point of MAGI's initial optimisation.
   - **Hidden reason for the default:** this is what the authors' 20,000 iterations guard
     against.
   - **Check:** a run is only valid if its samples actually vary.
4. **Hidden components dominate run time.** Unobserved states enter as all-NaN columns. Before
   sampling, MAGI jointly optimises their trajectories together with θ and the GP
   hyperparameters. On GLV (2 of 3 states hidden) this step took 70–180 s, most of a run.
5. **`skipMissingComponentOptimization` is not usable.** This option is undocumented: it skips
   the step in item 4. The hidden trajectories then start at the mean of the observed ones, and
   their GP hyperparameters are still optimised separately. On GLV and TCS the sampler never
   left its starting values (θ estimate = θ_init), even with 4000 iterations.
6. **Runs are not reproducible.** MAGI's C++ random number generator is not seeded from MATLAB.
   Repeated runs on identical data and starting values give different estimates. On GLV seed 1:
   relative error 0.24 in one run, 0.40 in another, both at 4000 iterations.

## 3. Wrapper settings (`EGM.estimate_MAGI`, `EGM/MAGI.m`)

| Setting | Value used | MagiSolver default | Note |
|---|---|---|---|
| Discretization (`level`) | 0: observation times only (21 points) | user choice; examples use 0 (Hes1, HIV) or 2 (FN) | halves the run time compared with level 1 |
| HMC iterations (`niterHmc`) | 4000 | 20000 | as accurate as 20000 on GLV, about 3.5× faster (Section 4) |
| Burn-in ratio | 0.5 | 0.5 | |
| Leapfrog steps (`nstepsHmc`) | 200 | 200 | |
| Step size factor | default (1) with MAGI's adaptation | 1 | |
| Band size (`bandSize`) | 40 | 20 | avoids the crash in Section 2, item 2 |
| Kernel | generalMatern | generalMatern | |
| Noise SD σ | estimated | estimated | MAGI assumes additive Gaussian noise; the simulated noise is multiplicative |
| Positive system | true | false | same positivity constraint as the other methods |
| Initial θ | the same perturbed initial estimate as the other methods | MAGI's own | |
| θ bounds | the same LB/UB as the other methods (EGM defaults) | [0, ∞) in the examples | |
| Hidden-state initialization | MAGI's own joint optimization | — | not skipped (Section 2, item 5) |
| ODE callbacks | hand-written, vectorized closed forms (`magi_model_GLV.m`) | user-supplied | match `System` to 1e-16; about 2× cheaper than the generic adapter |
| Point estimate | posterior mean of θ after burn-in | — | ICs are the posterior-mean trajectory at t0; fits come from ODE integration |

## 4. Tuning evidence (GLV, dt 0.5, noise 0.02, X3 observed, seeds 1–3)

Times are wall-clock with three runs in parallel. All runs used hand-written callbacks, level 0
and band size 40.

| Iterations | Step size | Acceptance | Rel. error (seeds 1, 2, 3) | Time per run |
|---|---|---|---|---|
| 1000 | default | 0 (stuck at initialization) | 0.02 (seed 1; at level 1: 0.05 and 0.30 on seeds 1, 2) | 90 s |
| 1000 | factor 0.1 / 0.01 / 0.001 | 0.7–1.0 | 0.03–0.54, poorly mixed | 90–160 s |
| 4000 | default | 0.78–0.87 | 0.24, 0.34, 0.37 | 156–213 s |
| 20000 (authors' default) | default | 0.59–0.82 | 0.39, 0.41, 0.41 | 574–627 s |

- **The posterior is wide.** In the properly mixed runs, the 95% intervals reach the lower bounds
  of both parameters (k1 ≈ 0.26–1.3, k2 ≈ 0.53–2.6; true values 1 and 2).
- **The posterior mean is therefore biased** with only X3 observed.
- **Optimisation end point vs posterior:** the accurate values in the first row are not the
  posterior. They are the end point of MAGI's initial optimisation, which the stuck chain
  reports back.
- **For comparison, on the same data:** EGM took 0.4–1.8 s (relative error 0.04 on seed 1) and
  TM 1–2 s (0.02).

## 5. Suggested text for the paper

> MAGI was run through the authors' MATLAB interface (github.com/wongswk/magi, commit ac05219)
> with their precompiled Windows binaries, BLAS/LAPACK from LAPACK for Windows 3.7.0, and the
> MinGW-w64 6.3.0 runtime libraries (libgcc_s_seh-1, libstdc++-6, libwinpthread-1,
> libquadmath-0) that the binaries require but the repository does not ship. To reduce its
> computing time without affecting accuracy, we discretized at the observation times only, used
> 4000 HMC iterations (half burn-in, the authors' step-size adaptation) instead of 20000, a band
> size of 40, and hand-coded vectorized ODE derivatives; on test runs these settings gave
> posterior means as accurate as the authors' defaults at about a third of the computing time.
