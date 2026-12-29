# nh2d: Differentiable 2D Non-Hydrostatic Atmospheric Model

[![License](https://img.shields.io/badge/License-BSD_2--Clause-blue.svg)](LICENSE)

**nh2d** is a differentiable two-dimensional (horizontal $x$ and vertical $\sigma$) non-hydrostatic spectral atmospheric dynamical core written in **base R** and **64-bit `torch` for R**.

It implements the non-hydrostatic formulation of **JAFES** (Juang 1992, 2000; Enomoto et al. 2008; Enomoto & Juang 2012) with selectable **specified** (DCT-II/DST-II perturbation) or **cyclic** (periodic orthonormal real Fourier) lateral boundary conditions, exact reverse-mode Adjoint (VJP), and a **double-backward JVP helper** built on `torch::autograd_grad`.

---

## Key Features

- **JAFES Non-Hydrostatic Core**: Hydrostatic $\sigma = \bar{p}/\bar{p}_s$ Lorenz vertical grid, spectrally filtered hydrostatic reference temperature $\bar{T} = \mathcal{F}_{N_H}(T)$, potential-temperature-conserving vertical advection, and Juang (2000) forward-time-weighted ($\alpha = 0.8$) semi-implicit Leapfrog time integration with Robert–Asselin filtering and $\nabla^{N_D}$ spectral hyperdiffusion.
- **Selectable Lateral Boundary Conditions** (`init_horizontal_grid(..., bc = ...)`):
  - `bc = "specified"`: Orthonormal DCT-II / DST-II perturbation basis ($u^* = 0$, $\partial(T^*, \pi^*, Q'^*, w^*)/\partial x = 0$ at $x = 0, L_x$), with optional lateral boundary sponge relaxation.
  - `bc = "cyclic"`: Orthonormal periodic real Fourier basis with exact spectral derivatives and prognostic domain-mean zonal wind `u_mean`.
- **Full 64-bit Automatic Differentiation**:
  - `jvp_double_backward(f, primals, tangents)`: Jacobian–Vector Product (Tangent Linear Model) via Townsend's double-backward trick using `torch::autograd_grad`.
  - `vjp_reverse(f, primals, cotangents)`: Reverse-mode Vector–Jacobian Product (Adjoint Model).
  - `adjoint_test(...)` and `taylor_test(...)`: Machine-precision adjoint identity verification ($< 10^{-14}$ relative error) and $O(\varepsilon)$ / $O(\varepsilon^2)$ Taylor convergence checks for both boundary conditions.
- **Classic Non-Hydrostatic Benchmarks**: Reproducible driver scripts for the **Robert (1993) rising warm bubble** and **Straka et al. (1993) cold bubble / density current** experiments, plotted exclusively with **base R graphics** and perceptual `hcl.colors()` palettes.

---

## Requirements

- **R** ($\ge 4.2$)
- R packages:
  - `torch` (with LibTorch installed and `torch_float64()` support)
  - `testthat` (for running the test suite)
- **Quarto** (optional, for building the HTML documentation in `docs/`)

---

## Repository Layout

```text
nh2d/
├── R/
│   ├── constants.R      # Physical constants (SI) and FP64 tensor helpers
│   ├── vertical.R       # Lorenz sigma grid, hydrostatics, vertical advection, SI operators
│   ├── grid.R           # Horizontal grid & spectral transforms (specified DCT/DST & cyclic Fourier)
│   ├── dynamics.R       # Non-hydrostatic tendencies, semi-implicit solver, Leapfrog integrator
│   ├── autograd.R       # Double-backward JVP helper, VJP, adjoint_test(), taylor_test()
│   └── nh2d.R           # Single entry-point loader: source("R/nh2d.R")
├── tests/
│   ├── test_vertical.R  # Lorenz vertical operator and energy-conservation tests
│   ├── test_horizontal.R# Specified & cyclic spectral transform and derivative tests
│   ├── test_dynamics.R  # Hydrostatic balance, exact Frechet linearization, SI & BC tests
│   ├── test_autograd.R  # JVP, Adjoint (< 1e-13), and Taylor convergence tests
│   └── run_all.R        # Master test runner
├── examples/
│   ├── warm_bubble.R         # Robert (1993) / Juang (2000) rising warm bubble benchmark
│   ├── cold_bubble.R         # Straka et al. (1993) / Juang (2000) cold bubble density current
│   └── adjoint_taylor_demo.R # Adjoint test, Taylor test, and warm-bubble sensitivity demo
├── docs/                # Quarto website documentation for GitHub Pages
│   ├── _quarto.yml
│   ├── index.qmd
│   ├── formulation.qmd
│   ├── differentiation.qmd
│   ├── benchmarks.qmd
│   └── reference.qmd
├── LICENSE              # BSD 2-Clause License
└── README.md
```

---

## Quickstart

### Minimal Integration Example

```r
source("R/nh2d.R")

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

### Running Tests

```bash
Rscript tests/run_all.R
```

### Running Benchmark & AD Drivers

```bash
Rscript examples/adjoint_taylor_demo.R
Rscript examples/warm_bubble.R
Rscript examples/cold_bubble.R
```

### Building and Publishing Documentation (Quarto / GitHub Pages)

Render the Quarto documentation locally:

```bash
quarto render docs
```

To publish to GitHub Pages:

```bash
quarto publish gh-pages docs
```

(Or configure GitHub Actions with `quarto-dev/quarto-actions/publish` targeting `docs/`.)

---

## License

`nh2d` is distributed under the **BSD 2-Clause License**. See [LICENSE](LICENSE) for details.
