library(testthat)
if (file.exists("R/nh2d.R")) source("R/nh2d.R") else source("../R/nh2d.R")

test_that("Lorenz vertical grid matrices satisfy exact energy-conserving adjoint identity", {
  vgrid <- init_vertical_grid(K = 20L)
  G <- as.matrix(vgrid$G_mat)
  C <- as.matrix(vgrid$C_mat)
  ds <- vgrid$dsigma_num

  # dsigma_k * C_{k,l} == G_{l,k} * dsigma_l
  lhs <- outer(ds, rep(1.0, vgrid$K)) * C
  rhs <- t(G) * outer(rep(1.0, vgrid$K), ds)
  expect_lt(max(abs(lhs - rhs)), 1e-14)

  # G is upper triangular, C is lower triangular
  expect_lt(max(abs(G[lower.tri(G)])), 1e-15)
  expect_lt(max(abs(C[upper.tri(C)])), 1e-15)

  # c_pi == C %*% 1
  c_pi_check <- as.numeric(C %*% rep(1.0, vgrid$K))
  expect_lt(max(abs(as.numeric(vgrid$c_pi) - c_pi_check)), 1e-14)
})

test_that("theta_vertical_advection_tend vanishes identically on isentropic profiles", {
  set.seed(514)
  vgrid <- init_vertical_grid(K = 25L)
  I <- 16L
  theta0 <- 300.0
  T_isen <- as_f64_tensor(outer(theta0 * (vgrid$sigma_full_num^KAPPA), rep(1.0, I)))
  sdot_int <- torch::torch_randn(c(vgrid$K - 1L, I), dtype = torch::torch_float64())
  z0 <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  sdot <- torch::torch_cat(list(z0, sdot_int, z0), dim = 1L)

  tend <- theta_vertical_advection_tend(T_isen, sdot, vgrid)
  scale_ref <- theta0 * as.numeric(sdot$abs()$max()) / min(vgrid$dsigma_num)
  expect_lt(as.numeric(tend$abs()$max()) / scale_ref, 1e-14)

  # On an isothermal profile T = T0, reduces to +kappa * T0 * (alpha*sdot_{k+1} + beta*sdot_k)/dsigma
  T0 <- 280.0
  T_iso <- torch::torch_full(c(vgrid$K, I), T0, dtype = torch::torch_float64())
  tend_iso <- theta_vertical_advection_tend(T_iso, sdot, vgrid)
  expected <- (
    vgrid$alpha$unsqueeze(2L) * sdot[2:(vgrid$K + 1L), , drop = FALSE] +
      vgrid$beta$unsqueeze(2L) * sdot[1:vgrid$K, , drop = FALSE]
  ) / vgrid$dsigma$unsqueeze(2L) * (KAPPA * T0)
  expect_lt(
    as.numeric((tend_iso - expected)$abs()$max()) / as.numeric(expected$abs()$max()),
    1e-14
  )
})

test_that("diagnose_nh_sigmadot and diagnose_hydrostatic_w are exact inverses", {
  set.seed(514)
  vgrid <- init_vertical_grid(K = 15L)
  I <- 12L
  div_g <- torch::torch_randn(c(vgrid$K, I), dtype = torch::torch_float64()) * 1e-4
  vg_pi <- torch::torch_randn(c(vgrid$K, I), dtype = torch::torch_float64()) * 1e-5
  cont <- diagnose_ps_tend_and_sigmadot(div_g, vg_pi, vgrid)

  # Exact boundary conditions on sigma_dot_hydro
  expect_equal(as.numeric(cont$sigma_dot[1, ]$abs()$max()), 0.0)
  expect_equal(as.numeric(cont$sigma_dot[vgrid$K + 1L, ]$abs()$max()), 0.0)

  T_bar <- torch::torch_full(c(vgrid$K, I), 290.0, dtype = torch::torch_float64()) +
    torch::torch_randn(c(vgrid$K, I), dtype = torch::torch_float64()) * 5.0
  M_phi <- torch::torch_randn(c(vgrid$K, I), dtype = torch::torch_float64()) * 0.5
  w_s <- torch::torch_randn(c(I), dtype = torch::torch_float64()) * 0.1

  w_hyd <- diagnose_hydrostatic_w(cont$sigma_dot, M_phi, T_bar, w_s, vgrid)
  sdot_back <- diagnose_nh_sigmadot(w_hyd, M_phi, T_bar, vgrid)
  expect_lt(as.numeric((sdot_back - cont$sigma_dot)$abs()$max()), 1e-15)
})

test_that("ln_sigma derivatives vanish on constant fields and match linear-in-sigma exact slopes", {
  vgrid <- init_vertical_grid(K = 18L)
  I <- 8L
  const_f <- torch::torch_full(c(vgrid$K, I), 42.0, dtype = torch::torch_float64())
  expect_lt(as.numeric(ln_sigma_derivative_full(const_f, vgrid)$abs()$max()), 1e-15)
  expect_lt(as.numeric(ln_sigma_derivative_half(const_f, vgrid)$abs()$max()), 1e-15)

  # For f(sigma) = sigma, d(sigma)/d(ln sigma) = sigma on uniform grid interior interfaces
  lin_f <- vgrid$sigma_full$unsqueeze(2L)$expand(c(vgrid$K, I))$clone()
  df_half <- ln_sigma_derivative_half(lin_f, vgrid)
  # Interior interfaces on uniform grid: 2 * sigma_h * (sigma_k - sigma_{k-1}) / (2 * ds) ~ sigma_h
  expect_lt(
    as.numeric((df_half[3:(vgrid$K - 1L), 1] - vgrid$sigma_half[3:(vgrid$K - 1L)])$abs()$max()),
    1e-2
  )
})
