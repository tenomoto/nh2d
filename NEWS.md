# Changelog

## nh2d 0.2.0 (2026-12-30)

### R Package Release
- Packaged `nh2d` as a standard installable R package (`DESCRIPTION`, `NAMESPACE`, `man/`, `tests/testthat/`, `.Rbuildignore`, `LICENSE` + `LICENSE.md`) passing `R CMD check` cleanly.
- Removed global side effects (`torch_set_default_dtype()` is no longer mutated on load); all operators enforce explicit `torch_float64()` tensors with tensor-left scalar arithmetic.
- Separated public API exports from internal helpers via `roxygen2`, added `nh2d_constants` alongside individual physical constants, and added S3 classes (`nh2d_vgrid`, `nh2d_grid`, `nh2d_base`, `nh2d_state`, `nh2d_si`) with `print()` methods.

### Idiomatic R / `torch` Refactoring & Performance
- Replaced `torch::torch_matmul()` with native R `%*%` (including 1-D by 2-D) and vectorized base R matrix construction (`lower.tri`, `diag<-`, `outer`, `diff`, `cbind`).
- Aligned semi-implicit solver notation 1-to-1 with `docs/formulation.qmd` (`r_pi`, `pi_alpha`, `D_alpha`, `w_alpha`, `qp_alpha`, `T_alpha`, `Aw_inv_*`, `W_D_*`, `tau_H`).
- Replaced 4 of 5 per-step 3-D `torch_bmm` calls in `solve_si_nh()` with mode-dispatched 2-D BLAS `%*%` operators and precomputed reciprocal dissipation denominators, reducing benchmark runtimes by **20–32%** with identical FP64 diagnostics.
- Ordered cyclic real Fourier modes as `[c_0, c_1..c_{Nx}, s_1..s_{Nx}]` for exact $O(K M)$ spectral derivatives and divergence inversion.
- Added `state_scale()`, `state_sub()`, `f64_zeros()`, `f64_full()`, and `f64_scalar()`.
- Prepared repository for public release on GitHub (`tenomoto/nh2d`) and GitHub Pages (`https://tenomoto.github.io/nh2d/`).

---

## nh2d 0.1.0 (2026-12-29)

- Initial release of the differentiable 2D $(x, \sigma)$ non-hydrostatic atmospheric model in base R and 64-bit `torch` for R.
- Implemented Lorenz vertical $\sigma$-coordinate discretization, forward-time-weighted semi-implicit Leapfrog solver, and selectable `specified` (DCT-II/DST-II) and `cyclic` (real Fourier) lateral boundary conditions.
- Implemented `jvp_double_backward()` (Townsend's double-backward trick via `autograd_grad`), `vjp_reverse()`, `adjoint_test()`, and `taylor_test()`.
- Added unit, dynamics, adjoint, and Taylor test suites, warm and cold bubble benchmark drivers (`examples/`), Quarto documentation (`docs/`), and BSD 2-Clause license.
