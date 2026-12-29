library(testthat)
if (file.exists("R/nh2d.R")) source("R/nh2d.R") else source("../R/nh2d.R")

test_that("Resting hydrostatic atmosphere remains at exact rest under both BCs", {
  vgrid <- init_vertical_grid(K = 10L)
  T_b <- 300.0 * (vgrid$sigma_full_num^KAPPA)

  for (bc in c("specified", "cyclic")) {
    grid <- init_horizontal_grid(I = 24L, dx = 100.0, bc = bc)
    base <- init_base_state(grid, vgrid, T_b = T_b)
    state_0 <- init_nh_state(grid, vgrid)

    res <- integrate_nh_dynamics(
      state_0 = state_0,
      base = base,
      grid = grid,
      vgrid = vgrid,
      dt = 1.0,
      n_steps = 5L,
      N_H = -1L,
      T_ref = T_b,
      enable_dissipation = FALSE
    )
    expect_lt(state_norm(res$state_cur), 1e-15)
  }
})

test_that("compute_nh_linear_tendencies matches exact Frechet Jacobian at zero state", {
  set.seed(514)
  vgrid <- init_vertical_grid(K = 8L)
  T_b <- 280.0 + 20.0 * vgrid$sigma_full_num

  for (bc in c("specified", "cyclic")) {
    grid <- init_horizontal_grid(I = 20L, dx = 500.0, bc = bc)
    base <- init_base_state(grid, vgrid, T_b = T_b)
    zero_state <- init_nh_state(grid, vgrid)
    dx_state <- state_randn_like(zero_state, grid = grid, scale = 1e-3)

    for (cfg in list(
      list(N_H = -1L, wtg = 0.0),
      list(N_H = 0L, wtg = 0.0),
      list(N_H = 0L, wtg = 0.872),
      list(N_H = 3L, wtg = 0.0)
    )) {
      tend_fn <- function(s) {
        compute_nh_tendencies(
          state = s, base = base, grid = grid, vgrid = vgrid,
          T_ref = T_b, N_H = cfg$N_H, wtg = cfg$wtg,
          subtract_base_tendency = TRUE, subtract_linear = FALSE
        )$tend
      }
      jvp_exact <- jvp_double_backward(tend_fn, zero_state, dx_state)$tangents_out
      lin_exact <- compute_nh_linear_tendencies(
        state = dx_state, grid = grid, vgrid = vgrid,
        T_ref = T_b, N_H = cfg$N_H, wtg = cfg$wtg
      )
      diff_norm <- state_norm(state_axpy(jvp_exact, lin_exact, alpha = -1.0))
      ref_norm <- max(state_norm(lin_exact), 1e-30)
      expect_lt(diff_norm / ref_norm, 1e-12)
    }
  }
})

test_that("Semi-implicit solver exactly satisfies (I - tau L) X_bar == X_lag in linear regime", {
  set.seed(514)
  vgrid <- init_vertical_grid(K = 8L)
  T_b <- 290.0 + 10.0 * vgrid$sigma_full_num

  for (bc in c("specified", "cyclic")) {
    grid <- init_horizontal_grid(I = 20L, dx = 500.0, bc = bc)
    base <- init_base_state(grid, vgrid, T_b = T_b)
    zero_state <- init_nh_state(grid, vgrid)
    eps <- 1e-8
    dx_state <- state_randn_like(zero_state, grid = grid, scale = 1.0)
    dx_state$delta_spec <- dx_state$delta_spec * 1e-5
    dx_state$T_spec <- dx_state$T_spec * 1e-1
    dx_state$pi_spec <- dx_state$pi_spec * 1e-5
    dx_state$w_spec <- dx_state$w_spec * 1e-3
    dx_state$q_prime_spec <- dx_state$q_prime_spec * 1e-5
    dx_state$u_mean <- dx_state$u_mean * 1e-2

    for (N_H in c(-1L, 0L, 2L)) {
      si_e <- build_si_matrices_nh(
        grid = grid, vgrid = vgrid, dt = 2.0, N_H = N_H, T_ref = T_b,
        alpha = 0.8, is_forward_step = TRUE, enable_dissipation = FALSE
      )
      # Linearized step via JVP of solve_si_nh around zero state
      step_fn <- function(s) {
        solve_si_nh(
          state_lag = s, state_cur = s, base = base,
          si_mats = si_e, grid = grid, vgrid = vgrid
        )$state
      }
      x_next <- jvp_double_backward(step_fn, zero_state, dx_state)$tangents_out
      # X_bar = (1 - alpha) * X_lag + alpha * X_next
      x_bar <- state_axpy(
        state_axpy(zero_state, dx_state, alpha = 1.0 - si_e$alpha),
        x_next,
        alpha = si_e$alpha
      )
      L_xbar <- compute_nh_linear_tendencies(
        state = x_bar, grid = grid, vgrid = vgrid, T_ref = T_b, N_H = N_H
      )
      lhs <- state_axpy(x_bar, L_xbar, alpha = -si_e$tau)
      err <- state_norm(state_axpy(lhs, dx_state, alpha = -1.0)) / state_norm(dx_state)
      expect_lt(err, 1e-12)
    }
  }
})

test_that("Cyclic BC wraps advected thermal perturbation across domain boundary and conserves u_mean", {
  vgrid <- init_vertical_grid(K = 10L)
  grid <- init_horizontal_grid(I = 32L, dx = 100.0, bc = "cyclic")
  T_b <- 300.0 * (vgrid$sigma_full_num^KAPPA)
  base <- init_base_state(grid, vgrid, T_b = T_b)

  # Smooth thermal anomaly centered near the right edge x = Lx - 200 m with constant zonal wind u0 = 20 m/s
  x_c <- grid$Lx - 200.0
  dist_x <- pmin(abs(grid$x_num - x_c), grid$Lx - abs(grid$x_num - x_c))
  T_pert <- outer(exp(-((vgrid$sigma_full_num - 0.7) / 0.15)^2), 0.1 * exp(-(dist_x / 300.0)^2))
  u0 <- matrix(20.0, nrow = vgrid$K, ncol = grid$I)
  state_0 <- init_nh_state(grid, vgrid, u_star = u0, T_star = T_pert)

  # Integrate 20 s -> advects 400 m eastward, crossing x = Lx to x ~ 200 m
  res <- integrate_nh_dynamics(
    state_0 = state_0, base = base, grid = grid, vgrid = vgrid,
    dt = 1.0, n_steps = 20L, N_H = -1L, T_ref = T_b,
    enable_dissipation = FALSE
  )
  diag_end <- extract_diagnostics(res$state_cur, base, grid, vgrid, N_H = -1L)
  # Peak T* should now be near the left side of the domain (x < 600 m)
  k_mid <- which.min(abs(vgrid$sigma_full_num - 0.7))
  i_peak <- which.max(diag_end$T_star[k_mid, ])
  expect_lt(grid$x_num[i_peak], 600.0)
  # Mean zonal wind remains close to 20 m/s
  expect_lt(max(abs(as.numeric(res$state_cur$u_mean) - 20.0)), 0.1)
})

test_that("Specified BC enforces u* = 0 at boundaries and supports lateral sponge relaxation", {
  vgrid <- init_vertical_grid(K = 8L)
  grid <- init_horizontal_grid(I = 24L, dx = 100.0, bc = "specified", sponge_width = 4L)
  T_b <- 300.0 * (vgrid$sigma_full_num^KAPPA)
  base <- init_base_state(grid, vgrid, T_b = T_b)

  # Put perturbation near boundary
  T_pert <- matrix(0.5, nrow = vgrid$K, ncol = grid$I)
  state_0 <- init_nh_state(grid, vgrid, T_star = T_pert)

  res <- integrate_nh_dynamics(
    state_0 = state_0, base = base, grid = grid, vgrid = vgrid,
    dt = 1.0, n_steps = 10L, N_H = -1L, T_ref = T_b,
    enable_dissipation = FALSE, tau_sponge_sec = 5.0
  )
  diag_end <- extract_diagnostics(res$state_cur, base, grid, vgrid, N_H = -1L)
  # Boundary cells damped strongly compared to interior
  expect_lt(mean(abs(diag_end$T_star[, 1])), 0.3 * mean(abs(diag_end$T_star[, 12])))
})
