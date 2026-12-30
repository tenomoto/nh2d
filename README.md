# nh2d: Differentiable 2D Non-Hydrostatic Atmospheric Modelling Framework

[![Version](https://img.shields.io/badge/version-0.2.0-brightgreen.svg)](NEWS.md)
[![License](https://img.shields.io/badge/License-BSD_2--Clause-blue.svg)](LICENSE.md)
[![Docs](https://img.shields.io/badge/docs-GitHub_Pages-informational.svg)](https://tenomoto.github.io/nh2d/)

**nh2d** is an R package implementing a differentiable two-dimensional (horizontal $x$ and vertical $\sigma$) non-hydrostatic spectral atmospheric dynamical core in **base R** and **64-bit `torch` for R**.

It follows the hydrostatic-$\sigma$ non-hydrostatic spectral formulation (Juang 1992, 2000; Enomoto et al. 2008; Enomoto & Juang 2012) as a composable functional framework: every vertical operator, horizontal spectral transform, semi-implicit solver step, and automatic-differentiation utility can be called standalone or composed into multi-step integrations, data assimilation experiments, or hybrid physics/ML models.

- **Repository**: [https://github.com/tenomoto/nh2d](https://github.com/tenomoto/nh2d)
- **Documentation**: [https://tenomoto.github.io/nh2d/](https://tenomoto.github.io/nh2d/)

---

## Key Features

- **Composable R Package Framework**: Clean public API exported via `NAMESPACE` with `roxygen2` help pages (`?solve_si_nh`, `?jvp_double_backward`, etc.), S3 classes (`nh2d_vgrid`, `nh2d_grid`, `nh2d_base`, `nh2d_state`, `nh2d_si`), and zero global side effects on load.
- **Non-Hydrostatic Spectral Core**: Hydrostatic $\sigma = \bar{p}/\bar{p}_s$ Lorenz vertical grid, spectrally filtered hydrostatic reference temperature $\bar{T} = \mathcal{F}_{N_H}(T)$, potential-temperature-conserving vertical advection, and Juang (2000) forward-time-weighted ($\alpha = 0.8$) semi-implicit Leapfrog integration with Robert–Asselin filtering and $\nabla^{N_D}$ spectral hyperdiffusion.
- **Selectable Lateral Boundary Conditions** (`init_horizontal_grid(..., bc = ...)`):
  - `bc = "specified"`: Orthonormal DCT-II / DST-II perturbation basis ($u^* = 0$, $\partial(T^*, \pi^*, Q'^*, w^*)/\partial x = 0$ at $x = 0, L_x$), with optional cosine-tapered Davies lateral sponge relaxation.
  - `bc = "cyclic"`: Orthonormal periodic real Fourier basis with exact $O(K M)$ spectral derivatives and prognostic domain-mean zonal wind `u_mean`.
- **Full 64-bit Automatic Differentiation**:
  - `jvp_double_backward(f, primals, tangents)`: Jacobian–Vector Product (Tangent Linear Model) via Townsend's (2017) double-backward trick using `torch::autograd_grad`.
  - `vjp_reverse(f, primals, cotangents)`: Reverse-mode Vector–Jacobian Product (Adjoint Model).
  - `adjoint_test(...)` and `taylor_test(...)`: Machine-precision adjoint identity verification ($\sim 2 \times 10^{-15}$ relative error) and $O(\varepsilon)$ / $O(\varepsilon^2)$ Taylor convergence checks for both boundary conditions.
- **Classic Non-Hydrostatic Benchmarks**: Reproducible driver scripts for the **Robert (1993) rising warm bubble** and **Straka et al. (1993) cold bubble / density current** experiments, plotted exclusively with **base R graphics** and perceptual `hcl.colors()` palettes.

---

## Installation

### Requirements

- **R** ($\ge 4.2$)
- R package `torch` (with LibTorch installed and `torch_float64()` support)
- Optional: `testthat` (tests), `quarto` (building HTML documentation in `docs/`)

### Install from GitHub or Local Source

```r
# From GitHub (using remotes or pak)
remotes::install_github("tenomoto/nh2d")
```

Or from a local checkout:

```bash
R CMD INSTALL .
```

---

## Quickstart

```r
library(nh2d)

vgrid <- init_vertical_grid(K = 20L)
grid  <- init_horizontal_grid(I = 64L, dx = 100.0, bc = "specified") # or bc = "cyclic"

T_b  <- 300.0 * (vgrid$sigma_full_num^KAPPA)
base <- init_base_state(grid, vgrid, T_b = T_b)

x_c <- 0.5 * grid$Lx
T_pert <- outer(
  sin(pi * vgrid$sigma_full_num),
  0.5 * exp(-((grid$x_num - x_c) / 400.0)^2)
)
state_0 <- init_nh_state(grid, vgrid, T_star = T_pert)

res <- integrate_nh_dynamics(
  state_0 = state_0, base = base, grid = grid, vgrid = vgrid,
  dt = 1.0, n_steps = 30L, N_H = -1L, T_ref = T_b
)
diag <- extract_diagnostics(res$state_cur, base, grid, vgrid, N_H = -1L)
```

---

## Repository Layout

```text
nh2d/
├── DESCRIPTION          # R package metadata (v0.2.0, Imports: torch)
├── NAMESPACE            # Exported API and torch imports (roxygen2)
├── LICENSE / LICENSE.md # BSD 2-Clause License
├── NEWS.md              # Release changelog
├── R/
│   ├── nh2d-package.R   # Package documentation & selective torch imports
│   ├── constants.R      # Physical constants (nh2d_constants) & FP64 helpers
│   ├── vertical.R       # Lorenz sigma grid, hydrostatics, vertical advection, SI operators
│   ├── grid.R           # Horizontal grid & spectral transforms (specified DCT/DST & cyclic Fourier)
│   ├── dynamics.R       # Non-hydrostatic tendencies, semi-implicit solver, Leapfrog integrator
│   └── autograd.R       # Double-backward JVP helper, VJP, adjoint_test(), taylor_test()
├── man/                 # R help pages generated by roxygen2
├── tests/
│   ├── testthat.R       # Standard testthat runner
│   └── testthat/        # Unit, dynamics, adjoint (< 1e-13), and Taylor tests
├── examples/
│   ├── warm_bubble.R         # Robert (1993) / Juang (2000) rising warm bubble benchmark
│   ├── cold_bubble.R         # Straka et al. (1993) / Juang (2000) cold bubble density current
│   └── adjoint_taylor_demo.R # Adjoint test, Taylor test, and warm-bubble sensitivity demo
└── docs/                # Quarto website documentation for GitHub Pages
```

---

## Tests, Benchmarks, and Documentation

### Running Package Tests & `R CMD check`

```r
testthat::test_local()
```

```bash
R CMD build . && R CMD check --no-manual nh2d_0.2.0.tar.gz
```

### Running Benchmark & AD Drivers

```bash
Rscript examples/adjoint_taylor_demo.R
Rscript examples/warm_bubble.R
Rscript examples/cold_bubble.R
```

### Building and Publishing Documentation (Quarto / GitHub Pages)

Run the three driver scripts above first to generate the figures under `docs/figures/`, then render and publish:

```bash
quarto render docs
quarto publish gh-pages docs
```

---

## References

- Enomoto, T., Ohfuchi, W., Nakamura, H., & Takahashi, K. (2008). Description of AFES 2: Improvements for high-resolution and coupled simulations. In *High Resolution Numerical Modelling of the Atmosphere and Ocean* (pp. 77–97). Springer.
- Enomoto, T., & Juang, H.-M. H. (2012). On the hydrostatic reference temperature in the non-hydrostatic spectral model.
- Juang, H.-M. H. (1992). A spectral fully compressible nonhydrostatic mesoscale model in hydrostatic sigma coordinates: Formulation and preliminary results. *Meteorology and Atmospheric Physics*, 50, 75–88.
- Juang, H.-M. H. (2000). The NCEP mesoscale spectral model: A revised version of the nonhydrostatic regional spectral model. *Monthly Weather Review*, 128(7), 2329–2362.
- Lorenz, E. N. (1960). Energy and numerical weather prediction. *Tellus*, 12(4), 364–373.
- Phillips, N. A. (1974). Application of Arakawa's energy-conserving layer model to operational numerical weather prediction. *NMC Office Note* 104, 40 pp.
- Robert, A. (1993). Bubble convection experiments with a semi-implicit formulation of the Euler equations. *Journal of the Atmospheric Sciences*, 50(13), 1865–1873.
- Straka, J. M., Wilhelmson, R. B., Wicker, L. J., Anderson, J. R., & Droegemeier, K. K. (1993). Numerical solutions of a non-linear density current: A benchmark solution and comparisons. *International Journal for Numerical Methods in Fluids*, 17(1), 1–22.
- Townsend, J. (2017). A new trick for calculating Jacobian vector products.

---

## License

`nh2d` is distributed under the **BSD 2-Clause License**. See [LICENSE.md](LICENSE.md) for details.
