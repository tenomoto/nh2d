library(testthat)
if (file.exists("R/nh2d.R")) source("R/nh2d.R") else source("../R/nh2d.R")

test_that("jvp_double_backward matches analytical derivatives for single tensors, lists, and unused slots", {
  set.seed(514)
  # 1. Single tensor nonlinear map
  x <- torch::torch_randn(c(5L), dtype = torch::torch_float64())
  v <- torch::torch_randn(c(5L), dtype = torch::torch_float64())
  A <- torch::torch_randn(c(4L, 5L), dtype = torch::torch_float64())
  f1 <- function(z) torch::torch_matmul(A, z^3) + torch::torch_sin(torch::torch_matmul(A, z))
  res1 <- jvp_double_backward(f1, x, v)
  exact1 <- torch::torch_matmul(A, 3.0 * (x^2) * v) +
    torch::torch_cos(torch::torch_matmul(A, x)) * torch::torch_matmul(A, v)
  expect_lt(as.numeric((res1$tangents_out - exact1)$abs()$max()), 1e-13)

  # 2. Named list with an unused input and a constant output
  p_list <- list(
    a = torch::torch_randn(c(3L), dtype = torch::torch_float64()),
    b = torch::torch_randn(c(3L), dtype = torch::torch_float64())
  )
  t_list <- list(
    a = torch::torch_randn(c(3L), dtype = torch::torch_float64()),
    b = torch::torch_randn(c(3L), dtype = torch::torch_float64())
  )
  f2 <- function(s) {
    list(
      y1 = s$a * s$a,
      y_const = torch::torch_ones(c(2L), dtype = torch::torch_float64())
    )
  }
  res2 <- jvp_double_backward(f2, p_list, t_list)
  expect_lt(as.numeric((res2$tangents_out$y1 - 2.0 * p_list$a * t_list$a)$abs()$max()), 1e-14)
  expect_equal(as.numeric(res2$tangents_out$y_const$abs()$max()), 0.0)
})

# Helper to build a nontrivial nonlinear base perturbation state for AD tests
make_nonlinear_test_setup <- function(bc, N_H = -1L, wtg = 0.0, n_steps = 5L) {
  vgrid <- init_vertical_grid(K = 10L)
  grid <- init_horizontal_grid(I = 24L, dx = 200.0, bc = bc)
  T_b <- 300.0 * (vgrid$sigma_full_num^KAPPA)
  base <- init_base_state(grid, vgrid, T_b = T_b)

  # Nonlinear initial state: smooth bubble + nonzero wind + nonzero w + nonzero Q' + nonzero pi*
  x_c <- 0.5 * grid$Lx
  T_pert <- outer(
    sin(pi * vgrid$sigma_full_num),
    1.5 * exp(-((grid$x_num - x_c) / 600.0)^2)
  )
  u_pert <- outer(
    0.5 + 0.5 * vgrid$sigma_full_num,
    2.0 * sin(2.0 * pi * grid$x_num / grid$Lx)
  )
  w_pert <- outer(
    sin(pi * vgrid$sigma_half_num),
    0.3 * cos(2.0 * pi * grid$x_num / grid$Lx)
  )
  qp_pert <- outer(
    sin(pi * vgrid$sigma_full_num),
    1e-4 * cos(2.0 * pi * grid$x_num / grid$Lx)
  )
  pi_pert <- 1e-4 * cos(2.0 * pi * grid$x_num / grid$Lx)

  state_0 <- init_nh_state(
    grid, vgrid,
    u_star = u_pert, T_star = T_pert, pi_star = pi_pert,
    w_star = w_pert, q_prime_star = qp_pert
  )
  if (bc == "cyclic") {
    state_0$u_mean <- torch::torch_full(c(vgrid$K), 3.0, dtype = torch::torch_float64())
  }

  si_e <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = 1.0, N_H = N_H, T_ref = T_b,
    wtg = wtg, is_forward_step = TRUE, nd_diff = 4L,
    enable_dissipation = TRUE, tau_diff_sec = 30.0, scalar_diff_ratio = 0.5
  )
  si_lf <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = 1.0, N_H = N_H, T_ref = T_b,
    wtg = wtg, is_forward_step = FALSE, nd_diff = 4L,
    enable_dissipation = TRUE, tau_diff_sec = 30.0, scalar_diff_ratio = 0.5
  )

  model_fn <- function(s0) {
    integrate_nh_dynamics(
      state_0 = s0, base = base, grid = grid, vgrid = vgrid,
      dt = 1.0, n_steps = n_steps,
      si_mats_euler = si_e, si_mats_lf = si_lf
    )$state_cur
  }

  list(grid = grid, vgrid = vgrid, base = base, state_0 = state_0, model_fn = model_fn)
}

test_that("Adjoint test passes to machine precision (< 1e-13) for specified and cyclic BCs", {
  set.seed(514)
  torch::torch_manual_seed(514)

  configs <- list(
    list(bc = "specified", N_H = -1L, wtg = 0.0, n_steps = 1L),
    list(bc = "specified", N_H = -1L, wtg = 0.0, n_steps = 5L),
    list(bc = "specified", N_H = 0L, wtg = 0.872, n_steps = 5L),
    list(bc = "cyclic", N_H = -1L, wtg = 0.0, n_steps = 1L),
    list(bc = "cyclic", N_H = -1L, wtg = 0.0, n_steps = 5L),
    list(bc = "cyclic", N_H = 0L, wtg = 0.0, n_steps = 5L)
  )

  for (cfg in configs) {
    setup <- make_nonlinear_test_setup(
      bc = cfg$bc, N_H = cfg$N_H, wtg = cfg$wtg, n_steps = cfg$n_steps
    )
    dx <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1e-2)
    y_hat <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1.0)

    adj <- adjoint_test(setup$model_fn, setup$state_0, dx, y_hat)
    expect_lt(
      adj$rel_err, 1e-13,
      label = sprintf(
        "Adjoint rel_err (bc=%s, N_H=%d, wtg=%.3f, steps=%d) = %.3e",
        cfg$bc, cfg$N_H, cfg$wtg, cfg$n_steps, adj$rel_err
      )
    )
  }
})

test_that("Taylor test confirms O(eps) forward and O(eps^2) centered convergence for both BCs", {
  set.seed(514)
  torch::torch_manual_seed(514)

  for (bc in c("specified", "cyclic")) {
    setup <- make_nonlinear_test_setup(bc = bc, N_H = -1L, wtg = 0.0, n_steps = 5L)
    dx <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1.0)
    # Physical scaling of perturbation components so nonlinear terms are well-conditioned
    dx$delta_spec <- dx$delta_spec * 1e-3
    dx$T_spec <- dx$T_spec * 1.0
    dx$pi_spec <- dx$pi_spec * 1e-4
    dx$w_spec <- dx$w_spec * 1e-1
    dx$q_prime_spec <- dx$q_prime_spec * 1e-4
    dx$u_mean <- dx$u_mean * 1.0

    eps_seq <- 10^seq(-1, -7, by = -1)
    tt <- taylor_test(setup$model_fn, setup$state_0, dx, epsilons = eps_seq)

    # 1. Forward JVP relative error decays linearly O(eps) across eps = 1e-1 .. 1e-5
    fwd_ratios <- tt$jvp_fwd_rel_err[1:4] / tt$jvp_fwd_rel_err[2:5]
    expect_true(all(fwd_ratios > 8.0 & fwd_ratios < 12.5))
    expect_lt(min(tt$jvp_fwd_rel_err), 1e-7)

    # 2. Centered JVP relative error decays quadratically O(eps^2) across eps = 1e-1 .. 1e-3
    ctr_ratios <- tt$jvp_ctr_rel_err[1:2] / tt$jvp_ctr_rel_err[2:3]
    expect_true(all(ctr_ratios > 70.0 & ctr_ratios < 130.0))
    expect_lt(min(tt$jvp_ctr_rel_err), 1e-10)

    # 3. Scalar gradient Taylor test: |1 - R1(eps)| decays at O(eps) to < 1e-5, remainder O(eps^2)
    grad_ratios <- tt$grad_one_minus_ratio[1:4] / tt$grad_one_minus_ratio[2:5]
    expect_true(all(grad_ratios > 8.0 & grad_ratios < 12.5))
    expect_lt(min(tt$grad_one_minus_ratio), 1e-5)
    rem_ratios <- tt$grad_taylor_rem[1:4] / tt$grad_taylor_rem[2:5]
    expect_true(all(rem_ratios > 70.0 & rem_ratios < 130.0))
  }
})
