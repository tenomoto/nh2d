# 2D (x, sigma) Non-Hydrostatic Spectral Dynamical Core for nh2d
# Follows the JAFES non-hydrostatic formulation (Juang 1992, 2000;
# Enomoto & Juang 2012) in pure base R and 64-bit torch for R.
# Supports both specified (DCT-II/DST-II perturbation) and cyclic (periodic
# real Fourier) lateral boundary conditions.

#' Batched matrix-vector product: (M, K_out, K_in) x (K_in, M) -> (K_out, M)
bmm_km <- function(mat_mkl, vec_lm) {
  torch::torch_bmm(
    mat_mkl,
    vec_lm$transpose(1L, 2L)$unsqueeze(3L)
  )$squeeze(3L)$transpose(1L, 2L)
}

#' Compute upper-atmosphere Rayleigh friction profile k_rayleigh(sigma_k) [s^-1]
#'
#' Matches `jafes.solver.compute_rayleigh_profile` (sponge active above sigma_top = 0.05).
compute_rayleigh_profile <- function(vgrid, tau_rayleigh_sec = 0.0, sigma_sponge = 0.05) {
  K <- vgrid$K
  if (is.null(tau_rayleigh_sec) || tau_rayleigh_sec <= 0.0) {
    return(torch::torch_zeros(K, dtype = torch::torch_float64()))
  }
  sf <- vgrid$sigma_full_num
  k_num <- ifelse(
    sf < sigma_sponge,
    (1.0 / as.numeric(tau_rayleigh_sec)) *
      (sin(0.5 * pi * (sigma_sponge - sf) / sigma_sponge)^2),
    0.0
  )
  as_f64_tensor(k_num)
}

#' Broadcast a scalar, 1D vertical profile (K,), or 2D array (K, I) to (K, I) tensor
broadcast_ki <- function(val, K, I) {
  t <- as_f64_tensor(val)
  if (t$ndim == 0L) {
    return(t$reshape(c(1L, 1L))$expand(c(K, I))$clone())
  }
  if (t$ndim == 1L) {
    n <- t$shape[1]
    if (n == 1L) {
      return(t$reshape(c(1L, 1L))$expand(c(K, I))$clone())
    }
    if (n == K) {
      return(t$unsqueeze(2L)$expand(c(K, I))$clone())
    }
    stop("Cannot broadcast 1D tensor of length ", n, " to (", K, ", ", I, ")")
  }
  if (t$ndim == 2L && t$shape[1] == K && t$shape[2] == I) {
    return(t)
  }
  stop("Expected shape (", K, ", ", I, "), got (", paste(t$shape, collapse = ", "), ")")
}

#' Broadcast a scalar or 1D horizontal array (I,) to (I,) tensor
broadcast_i <- function(val, I) {
  t <- as_f64_tensor(val)
  if (t$ndim == 0L) {
    return(t$reshape(1L)$expand(I)$clone())
  }
  if (t$ndim == 1L) {
    if (t$shape[1] == 1L) {
      return(t$expand(I)$clone())
    }
    if (t$shape[1] == I) {
      return(t)
    }
  }
  stop("Expected 1D tensor of length ", I, ", got (", paste(t$shape, collapse = ", "), ")")
}

#' Construct a 2D BaseState X_b(sigma, x) with precomputed horizontal derivatives
#'
#' @param grid Precomputed `nh2d_grid`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param T_b Base temperature [K]: scalar, length-K profile, or (K, I) array.
#' @param pi_b Base surface log-pressure ln(p_{s,b}): scalar or length-I array.
#'   Defaults to `log(p_surf_ref)`.
#' @param p_surf_ref Reference surface pressure [Pa] (default `1e5`).
#' @param u_b Base horizontal wind [m s^-1]: scalar, length-K, or (K, I).
#' @param w_b Base interface vertical velocity [m s^-1]: scalar, length-(K+1), or (K+1, I).
#' @param q_prime_b Base NH log-pressure perturbation: scalar, length-K, or (K, I).
#' @param phi_s Surface geopotential [m^2 s^-2]: scalar or length-I (default 0).
#' @return A named list (`nh2d_base`) of float64 `torch_tensor`s.
init_base_state <- function(
  grid,
  vgrid,
  T_b = 300.0,
  pi_b = NULL,
  p_surf_ref = 1.0e5,
  u_b = 0.0,
  w_b = 0.0,
  q_prime_b = 0.0,
  phi_s = 0.0
) {
  K <- vgrid$K
  I <- grid$I

  u_b_t <- broadcast_ki(u_b, K, I)
  w_b_t <- broadcast_ki(w_b, K + 1L, I)
  T_b_t <- broadcast_ki(T_b, K, I)
  qp_b_t <- broadcast_ki(q_prime_b, K, I)
  pi_b_t <- if (is.null(pi_b)) {
    torch::torch_full(c(I), log(as.numeric(p_surf_ref)), dtype = torch::torch_float64())
  } else {
    broadcast_i(pi_b, I)
  }
  phi_s_t <- broadcast_i(phi_s, I)

  du_b_dx <- centered_grid_dx(u_b_t, grid)
  dw_b_dx <- centered_grid_dx(w_b_t, grid)
  dT_b_dx <- centered_grid_dx(T_b_t, grid)
  dqp_b_dx <- centered_grid_dx(qp_b_t, grid)
  dpi_b_dx <- centered_grid_dx(pi_b_t, grid)
  dphis_dx <- centered_grid_dx(phi_s_t, grid)

  # Detect horizontally uniform resting base state for exact zero base-tendency fast path
  is_resting_uniform <- (
    as.numeric(u_b_t$detach()$abs()$max()) == 0.0 &&
      as.numeric(w_b_t$detach()$abs()$max()) == 0.0 &&
      as.numeric(qp_b_t$detach()$abs()$max()) == 0.0 &&
      as.numeric(dT_b_dx$detach()$abs()$max()) == 0.0 &&
      as.numeric(dpi_b_dx$detach()$abs()$max()) == 0.0 &&
      as.numeric(dphis_dx$detach()$abs()$max()) == 0.0
  )

  structure(
    list(
      u_b = u_b_t,
      w_b = w_b_t,
      T_b = T_b_t,
      pi_b = pi_b_t,
      q_prime_b = qp_b_t,
      phi_s = phi_s_t,
      du_b_dx = du_b_dx,
      dw_b_dx = dw_b_dx,
      dT_b_dx = dT_b_dx,
      dqp_b_dx = dqp_b_dx,
      dpi_b_dx = dpi_b_dx,
      dphis_dx = dphis_dx,
      is_resting_uniform = is_resting_uniform
    ),
    class = "nh2d_base"
  )
}

#' Construct a prognostic 2D NHState X*(sigma, x, t) in spectral space
#'
#' State fields (all float64 `torch_tensor`s):
#' - `delta_spec`: `(K, M)` spectral horizontal divergence D*
#' - `T_spec`: `(K, M)` spectral temperature perturbation T*
#' - `pi_spec`: `(M,)` spectral surface log-pressure perturbation pi*
#' - `w_spec`: `(K + 1, M)` spectral interface vertical velocity perturbation w*
#' - `q_prime_spec`: `(K, M)` spectral non-hydrostatic log-pressure perturbation Q'*
#' - `u_mean`: `(K,)` domain-mean zonal wind perturbation (prognostic in `"cyclic"`, zero in `"specified"`)
init_nh_state <- function(
  grid,
  vgrid,
  u_star = NULL,
  T_star = NULL,
  pi_star = NULL,
  w_star = NULL,
  q_prime_star = NULL,
  delta_spec = NULL,
  T_spec = NULL,
  pi_spec = NULL,
  w_spec = NULL,
  q_prime_spec = NULL,
  u_mean = NULL
) {
  K <- vgrid$K
  I <- grid$I
  M <- grid$M

  if (is.null(delta_spec) || is.null(u_mean)) {
    if (!is.null(u_star)) {
      u_g <- broadcast_ki(u_star, K, I)
      ud <- u_to_div_spec(u_g, grid)
      delta_sp <- if (is.null(delta_spec)) ud$delta_spec else (as_f64_tensor(delta_spec) * grid$div_mask$unsqueeze(1L))
      u_m <- if (is.null(u_mean)) ud$u_mean else as_f64_tensor(u_mean)
    } else {
      delta_sp <- if (is.null(delta_spec)) {
        torch::torch_zeros(c(K, M), dtype = torch::torch_float64())
      } else {
        as_f64_tensor(delta_spec) * grid$div_mask$unsqueeze(1L)
      }
      u_m <- if (is.null(u_mean)) {
        torch::torch_zeros(c(K), dtype = torch::torch_float64())
      } else {
        as_f64_tensor(u_mean)
      }
    }
  } else {
    delta_sp <- as_f64_tensor(delta_spec) * grid$div_mask$unsqueeze(1L)
    u_m <- as_f64_tensor(u_mean)
  }

  if (grid$bc == "specified") {
    u_m <- torch::torch_zeros(c(K), dtype = torch::torch_float64())
  }

  T_sp <- if (!is.null(T_spec)) {
    as_f64_tensor(T_spec)
  } else if (!is.null(T_star)) {
    grid_to_spec(broadcast_ki(T_star, K, I), grid, basis = "c")
  } else {
    torch::torch_zeros(c(K, M), dtype = torch::torch_float64())
  }

  pi_sp <- if (!is.null(pi_spec)) {
    as_f64_tensor(pi_spec)
  } else if (!is.null(pi_star)) {
    grid_to_spec(broadcast_i(pi_star, I), grid, basis = "c")
  } else {
    torch::torch_zeros(c(M), dtype = torch::torch_float64())
  }

  w_sp <- if (!is.null(w_spec)) {
    as_f64_tensor(w_spec)
  } else if (!is.null(w_star)) {
    grid_to_spec(broadcast_ki(w_star, K + 1L, I), grid, basis = "c")
  } else {
    torch::torch_zeros(c(K + 1L, M), dtype = torch::torch_float64())
  }

  qp_sp <- if (!is.null(q_prime_spec)) {
    as_f64_tensor(q_prime_spec)
  } else if (!is.null(q_prime_star)) {
    grid_to_spec(broadcast_ki(q_prime_star, K, I), grid, basis = "c")
  } else {
    torch::torch_zeros(c(K, M), dtype = torch::torch_float64())
  }

  list(
    delta_spec = delta_sp,
    T_spec = T_sp,
    pi_spec = pi_sp,
    w_spec = w_sp,
    q_prime_spec = qp_sp,
    u_mean = u_m
  )
}

#' Evaluate full nonlinear 2D non-hydrostatic tendencies in grid space at X = X_b + X*
evaluate_full_grid_tendencies <- function(
  state,
  base,
  grid,
  vgrid,
  N_H = NULL,
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  I <- grid$I
  cv_dry <- cp_dry - r_dry
  gamma <- cp_dry / cv_dry
  kappa <- r_dry / cp_dry

  # 1. Synthesize perturbation fields and exact spectral horizontal derivatives
  u_star <- div_spec_to_u(state$delta_spec, grid, u_mean = state$u_mean)
  delta_star <- spec_to_grid(state$delta_spec * grid$div_mask$unsqueeze(1L), grid, basis = "c")
  T_star <- spec_to_grid(state$T_spec, grid, basis = "c")
  pi_star <- spec_to_grid(state$pi_spec, grid, basis = "c")
  w_star <- spec_to_grid(state$w_spec, grid, basis = "c")
  qp_star <- spec_to_grid(state$q_prime_spec, grid, basis = "c")

  dT_star_dx <- spec_dx_to_grid(state$T_spec, grid)
  dpi_star_dx <- spec_dx_to_grid(state$pi_spec, grid)
  dw_star_dx <- spec_dx_to_grid(state$w_spec, grid)
  dqp_star_dx <- spec_dx_to_grid(state$q_prime_spec, grid)

  # 2. Reconstruct full fields X = X_b + X*
  u <- base$u_b + u_star
  w <- base$w_b + w_star
  T_full <- base$T_b + T_star
  pi_full <- base$pi_b + pi_star
  qp <- base$q_prime_b + qp_star

  du_dx <- base$du_b_dx + delta_star
  delta <- du_dx
  dT_dx <- base$dT_b_dx + dT_star_dx
  dpi_dx <- base$dpi_b_dx + dpi_star_dx
  dw_dx <- base$dw_b_dx + dw_star_dx
  dqp_dx <- base$dqp_b_dx + dqp_star_dx

  # 3. Spectral hydrostatic temperature diagnosis: T_bar = T_b + T_bar*, T' = T'*
  filt_T <- filter_hydrostatic_temperature(
    state$T_spec,
    grid,
    N_H = N_H,
    space = "spec",
    wtg = wtg,
    hydrostatic_scale_m = hydrostatic_scale_m
  )
  T_bar_star_spec <- filt_T$T_bar
  T_prime_star_spec <- filt_T$T_prime
  T_bar_star <- spec_to_grid(T_bar_star_spec, grid, basis = "c")
  T_prime <- spec_to_grid(T_prime_star_spec, grid, basis = "c")
  T_bar <- base$T_b + T_bar_star

  dTbar_dx <- base$dT_b_dx + spec_dx_to_grid(T_bar_star_spec, grid)

  # 4. Exact Juang (1992, 2000) hydrostatic geopotential phi_bar = phi_s + R * G @ T_bar
  phi_bar <- diagnose_geopotential(T_bar, phi_s = base$phi_s, vgrid = vgrid, r_dry = r_dry)
  dphibar_dx <- base$dphis_dx$unsqueeze(1L) + torch::torch_matmul(vgrid$G_mat, dTbar_dx) * r_dry

  # 5. Hydrostatic continuity and hydrostatic geopotential tendency d(phi_bar)/dt
  v_dot_grad_pi <- u * dpi_dx$unsqueeze(1L)
  cont <- diagnose_ps_tend_and_sigmadot(delta, v_dot_grad_pi, vgrid)
  dpi_dt <- cont$dpi_dt
  sigma_dot_hydro <- cont$sigma_dot
  mass_div <- cont$mass_div
  omega_over_p <- diagnose_omega_over_p(mass_div, v_dot_grad_pi, vgrid)

  dTbar_dt_hydro_raw <- -u * dTbar_dx -
    vertical_advection_term(T_bar, sigma_dot_hydro, vgrid) +
    T_bar * omega_over_p * kappa

  dTbar_dt_hydro_raw_spec <- grid_to_spec(dTbar_dt_hydro_raw, grid, basis = "c")
  filt_dTbar <- filter_hydrostatic_temperature(
    dTbar_dt_hydro_raw_spec,
    grid,
    N_H = N_H,
    space = "spec",
    wtg = wtg,
    hydrostatic_scale_m = hydrostatic_scale_m
  )
  dTbar_dt_hydro_spec <- filt_dTbar$T_bar
  dTbar_dt_hydro <- spec_to_grid(dTbar_dt_hydro_spec, grid, basis = "c")
  dTbar_dt_diff <- spec_to_grid(dTbar_dt_hydro_spec - dTbar_dt_hydro_raw_spec, grid, basis = "c")
  dphibar_dt <- torch::torch_matmul(vgrid$G_mat, dTbar_dt_hydro) * r_dry
  M_phi <- dphibar_dt + u * dphibar_dx

  # 6. Kinematic boundary conditions, NH sigma_dot, and hydrostatic departure dw_nh
  w_s <- (u[K, ] * base$dphis_dx) / gravity
  w_top <- M_phi[1:1, , drop = FALSE] / gravity
  if (K >= 2L) {
    w_eff <- torch::torch_cat(
      list(w_top, w[2:K, , drop = FALSE], w_s$unsqueeze(1L)),
      dim = 1L
    )
  } else {
    w_eff <- torch::torch_cat(list(w_top, w_s$unsqueeze(1L)), dim = 1L)
  }

  sigma_dot <- diagnose_nh_sigmadot(w_eff, M_phi, T_bar, vgrid, gravity = gravity, r_dry = r_dry)
  w_hydro <- diagnose_hydrostatic_w(
    sigma_dot_hydro = sigma_dot_hydro,
    M_phi_full = M_phi,
    T_bar_full = T_bar,
    w_s = w_s,
    vgrid = vgrid,
    gravity = gravity,
    r_dry = r_dry
  )
  dw_nh <- w_eff - w_hydro
  dsdot <- sigma_dot - sigma_dot_hydro

  # 7. Lorenz vertical derivatives, discrete hydrostatic-consistent D_3, and N / N_half
  dqp_dlns_full <- ln_sigma_derivative_full(qp, vgrid)
  dqp_dlns_half <- ln_sigma_derivative_half(qp, vgrid)

  ds_col <- vgrid$dsigma$unsqueeze(2L)
  sf_col <- vgrid$sigma_full$unsqueeze(2L)
  dw_nh_dsigma <- (dw_nh[2:(K + 1L), , drop = FALSE] - dw_nh[1:K, , drop = FALSE]) / ds_col
  D3_hydro <- -(omega_over_p / gamma) + (dTbar_dt_diff / T_bar)
  D3 <- D3_hydro - (sf_col * dw_nh_dsigma * gravity) / (T_bar * r_dry)

  T_ratio_full <- T_prime / T_bar
  N_factor <- T_ratio_full + dqp_dlns_full + T_ratio_full * dqp_dlns_full

  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  if (K >= 2L) {
    T_ratio_int <- 0.5 * (T_ratio_full[2:K, , drop = FALSE] + T_ratio_full[1:(K - 1L), , drop = FALSE])
    T_ratio_half <- torch::torch_cat(list(zeros_row, T_ratio_int, zeros_row), dim = 1L)
  } else {
    T_ratio_half <- torch::torch_cat(list(zeros_row, zeros_row), dim = 1L)
  }
  N_half <- T_ratio_half + dqp_dlns_half + T_ratio_half * dqp_dlns_half

  # 8a. Horizontal momentum tendency
  vadv_u <- vertical_advection_term(u, sigma_dot, vgrid)
  du_dt <- -u * du_dx - vadv_u -
    (T_full * (dpi_dx$unsqueeze(1L) + dqp_dx) * r_dry + (1.0 + N_factor) * dphibar_dx)

  # 8b. Potential-temperature-conserving thermodynamic tendency
  c_pi_col <- lorenz_cpi_weights(vgrid)$unsqueeze(2L)
  dsdot_over_sigma <- (
    vgrid$alpha$unsqueeze(2L) * dsdot[2:(K + 1L), , drop = FALSE] +
      vgrid$beta$unsqueeze(2L) * dsdot[1:K, , drop = FALSE]
  ) / ds_col
  dqp_comp <- (sf_col * dw_nh_dsigma * (gamma * gravity)) / (T_bar * r_dry) -
    (dTbar_dt_diff / T_bar) * gamma -
    dsdot_over_sigma
  p_work_nh <- dqp_comp + c_pi_col * dpi_dt$unsqueeze(1L) + v_dot_grad_pi
  dT_dt <- -u * dT_dx +
    theta_vertical_advection_tend(T_full, sigma_dot, vgrid, r_dry = r_dry, cp_dry = cp_dry) +
    T_full * p_work_nh * kappa

  # 8c. Half-level vertical velocity tendency
  if (K >= 2L) {
    u_half_int <- 0.5 * (u[2:K, , drop = FALSE] + u[1:(K - 1L), , drop = FALSE])
    hadv_w_int <- u_half_int * dw_dx[2:K, , drop = FALSE]
    hadv_w <- torch::torch_cat(list(zeros_row, hadv_w_int, zeros_row), dim = 1L)
  } else {
    hadv_w <- torch::torch_cat(list(zeros_row, zeros_row), dim = 1L)
  }
  vadv_w <- half_level_vertical_advection_term(w_eff, sigma_dot, vgrid)
  dw_dt_raw <- -hadv_w - vadv_w + N_half * gravity
  dw_s_dt <- (du_dt[K, ] * base$dphis_dx) / gravity
  dw_dt <- torch::torch_cat(
    list(dw_dt_raw[1:K, , drop = FALSE], dw_s_dt$unsqueeze(1L)),
    dim = 1L
  )

  # 8d. Non-hydrostatic log-pressure tendency
  vadv_qp <- vertical_advection_term(qp, sigma_dot, vgrid)
  dqp_dt <- dqp_comp - u * dqp_dx - vadv_qp

  w_full <- 0.5 * (w_eff[1:K, , drop = FALSE] + w_eff[2:(K + 1L), , drop = FALSE])

  diag <- list(
    u = u,
    w = w_eff,
    w_full = w_full,
    T = T_full,
    pi = pi_full,
    q_prime = qp,
    u_star = u_star,
    T_star = T_star,
    pi_star = pi_star,
    T_bar = T_bar,
    T_prime = T_prime,
    delta = delta,
    phi_bar = phi_bar,
    w_s = w_s,
    D3 = D3,
    N_factor = N_factor,
    N_half = N_half,
    dpi_dt = dpi_dt,
    sigma_dot = sigma_dot,
    sigma_dot_hydro = sigma_dot_hydro,
    omega_over_p = omega_over_p
  )

  list(
    tend = list(
      du_dt = du_dt,
      dT_dt = dT_dt,
      dpi_dt = dpi_dt,
      dw_dt = dw_dt,
      dqp_dt = dqp_dt
    ),
    diag = diag
  )
}

#' Evaluate exact linearized semi-implicit operator tendencies L(X*) around T_ref(sigma_k)
compute_nh_linear_tendencies <- function(
  state,
  grid,
  vgrid,
  T_ref,
  N_H = NULL,
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY,
  vmat = NULL
) {
  K <- vgrid$K
  T_ref_t <- as_f64_tensor(T_ref)
  if (T_ref_t$ndim == 0L || T_ref_t$shape[1] == 1L) {
    T_ref_t <- T_ref_t$reshape(1L)$expand(K)$clone()
  }
  if (is.null(vmat)) {
    vmat <- compute_nh_semi_implicit_matrices(
      T_ref_t, vgrid, gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
    )
  }

  delta_sp <- state$delta_spec * grid$div_mask$unsqueeze(1L)
  T_sp <- state$T_spec
  pi_sp <- state$pi_spec
  w_sp <- state$w_spec
  qp_sp <- state$q_prime_spec

  chi <- chi_mask_1d(grid, N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m)
  T_bar_sp <- T_sp * chi$unsqueeze(1L)
  T_prime_sp <- T_sp - T_bar_sp

  # (d pi* / dt)_L = -nu^T D*
  pi_lin <- -torch::torch_matmul(vmat$nu_vec$unsqueeze(1L), delta_sp)$squeeze(1L)

  # (dD*/dt)_L = -nabla^2 [R * G @ T_bar* + R * T_0 * pi* + R * T_0 * Q'*]
  phi_bar_lin <- torch::torch_matmul(vgrid$G_mat, T_bar_sp) * r_dry
  T_ref_col <- T_ref_t$unsqueeze(2L)
  rt0_qs <- T_ref_col * pi_sp$unsqueeze(1L) * r_dry
  rt0_qp <- T_ref_col * qp_sp * r_dry
  delta_lin <- (-grid$lap$unsqueeze(1L) * (phi_bar_lin + rt0_qs + rt0_qp)) *
    grid$div_mask$unsqueeze(1L)

  # (dw*/dt)_L = C_nh @ T'* + D_nh @ Q'*
  w_lin <- torch::torch_matmul(vmat$C_nh, T_prime_sp) +
    torch::torch_matmul(vmat$D_nh, qp_sp)

  # (dQ'*/dt)_L = -F_nh(chi) @ D* + E_nh @ w*
  F_low_D <- torch::torch_matmul(vmat$F_nh_low, delta_sp)
  F_high_D <- torch::torch_matmul(vmat$F_nh_high, delta_sp)
  F_D <- chi$unsqueeze(1L) * F_low_D + (1.0 - chi$unsqueeze(1L)) * F_high_D
  qp_lin <- -F_D + torch::torch_matmul(vmat$E_nh, w_sp)

  # (dT*/dt)_L = -H_nh(chi) @ D* + G_nh @ w*
  H_low_D <- torch::torch_matmul(vmat$H_nh_low, delta_sp)
  H_high_D <- torch::torch_matmul(vmat$H_nh_high, delta_sp)
  H_D <- chi$unsqueeze(1L) * H_low_D + (1.0 - chi$unsqueeze(1L)) * H_high_D
  T_lin <- -H_D + torch::torch_matmul(vmat$G_nh, w_sp)

  list(
    delta_spec = delta_lin,
    T_spec = T_lin,
    pi_spec = pi_lin,
    w_spec = w_lin,
    q_prime_spec = qp_lin,
    u_mean = torch::torch_zeros(c(K), dtype = torch::torch_float64())
  )
}

#' Compute spectral perturbation tendencies dX*/dt (optionally nonlinear-only)
compute_nh_tendencies <- function(
  state,
  base,
  grid,
  vgrid,
  T_ref = 300.0,
  N_H = NULL,
  wtg = 0.0,
  subtract_base_tendency = TRUE,
  subtract_linear = FALSE,
  base_tend = NULL,
  tendency_blend_weight = NULL,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY,
  vmat = NULL
) {
  ev <- evaluate_full_grid_tendencies(
    state = state,
    base = base,
    grid = grid,
    vgrid = vgrid,
    N_H = N_H,
    wtg = wtg,
    hydrostatic_scale_m = hydrostatic_scale_m,
    gravity = gravity,
    r_dry = r_dry,
    cp_dry = cp_dry
  )
  du_dt <- ev$tend$du_dt
  dT_dt <- ev$tend$dT_dt
  dpi_dt <- ev$tend$dpi_dt
  dw_dt <- ev$tend$dw_dt
  dqp_dt <- ev$tend$dqp_dt

  if (!is.null(base_tend)) {
    du_dt <- du_dt - base_tend$u_b
    dT_dt <- dT_dt - base_tend$T_b
    dpi_dt <- dpi_dt - base_tend$pi_b
    dw_dt <- dw_dt - base_tend$w_b
    dqp_dt <- dqp_dt - base_tend$q_prime_b
  } else if (subtract_base_tendency && !isTRUE(base$is_resting_uniform)) {
    zero_state <- init_nh_state(grid, vgrid)
    ev_b <- evaluate_full_grid_tendencies(
      state = zero_state,
      base = base,
      grid = grid,
      vgrid = vgrid,
      N_H = N_H,
      wtg = wtg,
      hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity,
      r_dry = r_dry,
      cp_dry = cp_dry
    )
    du_dt <- du_dt - ev_b$tend$du_dt
    dT_dt <- dT_dt - ev_b$tend$dT_dt
    dpi_dt <- dpi_dt - ev_b$tend$dpi_dt
    dw_dt <- dw_dt - ev_b$tend$dw_dt
    dqp_dt <- dqp_dt - ev_b$tend$dqp_dt
  }

  if (!is.null(tendency_blend_weight)) {
    bw <- tendency_blend_weight
    du_dt <- du_dt * bw$unsqueeze(1L)
    dT_dt <- dT_dt * bw$unsqueeze(1L)
    dpi_dt <- dpi_dt * bw
    dw_dt <- dw_dt * bw$unsqueeze(1L)
    dqp_dt <- dqp_dt * bw$unsqueeze(1L)
  }

  ud_t <- u_to_div_spec(du_dt, grid)
  delta_t <- ud_t$delta_spec
  u_mean_t <- ud_t$u_mean
  T_t <- grid_to_spec(dT_dt, grid, basis = "c")
  pi_t <- grid_to_spec(dpi_dt, grid, basis = "c")
  w_t <- grid_to_spec(dw_dt, grid, basis = "c")
  qp_t <- grid_to_spec(dqp_dt, grid, basis = "c")

  if (subtract_linear) {
    lin <- compute_nh_linear_tendencies(
      state = state,
      grid = grid,
      vgrid = vgrid,
      T_ref = T_ref,
      N_H = N_H,
      wtg = wtg,
      hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity,
      r_dry = r_dry,
      cp_dry = cp_dry,
      vmat = vmat
    )
    delta_t <- (delta_t - lin$delta_spec) * grid$div_mask$unsqueeze(1L)
    T_t <- T_t - lin$T_spec
    pi_t <- pi_t - lin$pi_spec
    w_t <- w_t - lin$w_spec
    qp_t <- qp_t - lin$q_prime_spec
  }

  tend_state <- list(
    delta_spec = delta_t,
    T_spec = T_t,
    pi_spec = pi_t,
    w_spec = w_t,
    q_prime_spec = qp_t,
    u_mean = u_mean_t
  )
  list(tend = tend_state, diag = ev$diag)
}

#' Precompute forward-time-weighted Lorenz vertical acoustic & Helmholtz SI matrices
#'
#' Matches `jafes.regional.build_si_matrices_nh` for 2D (x, sigma) grids with either
#' `bc = "specified"` or `bc = "cyclic"`.
build_si_matrices_nh <- function(
  grid,
  vgrid,
  dt,
  N_H = NULL,
  T_ref = 300.0,
  alpha = 0.8,
  wtg = 0.0,
  is_forward_step = FALSE,
  ra_coeff = 0.08,
  nd_diff = 4L,
  enable_dissipation = TRUE,
  tau_diff_sec = 120.0,
  scalar_diff_ratio = 1.0,
  diffuse_pi = TRUE,
  enable_rayleigh = FALSE,
  tau_rayleigh_sec = 300.0,
  tau_sponge_sec = 0.0,
  blend_boundary_tendency = NULL,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  M <- grid$M
  n_unique <- grid$n_unique
  T0_num <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0_num) == 1L) T0_num <- rep(T0_num, K)

  dt_val <- as.numeric(dt)
  alpha_val <- as.numeric(alpha)
  wtg_val <- as.numeric(wtg)
  dt_span <- if (is_forward_step) dt_val else (2.0 * dt_val)
  tau <- alpha_val * dt_span
  tau_sq <- tau * tau

  vmat <- compute_nh_semi_implicit_matrices(
    T0_num, vgrid, gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
  )
  nu_num <- as.numeric(vmat$nu_vec)
  Q_H_num <- as.matrix(vmat$tau_mat)
  B_hydro_num <- as.matrix(vmat$gravity_wave_mat)
  G_num <- as.matrix(vgrid$G_mat)

  C_nh_num <- as.matrix(vmat$C_nh)
  D_nh_num <- as.matrix(vmat$D_nh)
  E_nh_num <- as.matrix(vmat$E_nh)
  G_nh_num <- as.matrix(vmat$G_nh)
  F_low_num <- as.matrix(vmat$F_nh_low)
  F_high_num <- as.matrix(vmat$F_nh_high)
  H_low_num <- as.matrix(vmat$H_nh_low)
  H_high_num <- as.matrix(vmat$H_nh_high)

  eye_K <- diag(K)
  eye_Kp1 <- diag(K + 1L)

  # 1. Vertical interface acoustic operators X3 (low: chi=1, high: chi=0)
  X3_low_raw <- eye_Kp1 - tau_sq * (D_nh_num %*% E_nh_num)
  scale_low <- 1.0 / diag(X3_low_raw)
  Av_low <- scale_low * X3_low_raw
  Av_inv_low <- solve(Av_low)
  X4_low_scaled <- scale_low * (tau_sq * (D_nh_num %*% F_low_num))
  W_D_low <- -(Av_inv_low %*% X4_low_scaled)

  X3_high_raw <- eye_Kp1 - tau_sq * ((C_nh_num %*% G_nh_num) + (D_nh_num %*% E_nh_num))
  scale_high <- 1.0 / diag(X3_high_raw)
  Av_high <- scale_high * X3_high_raw
  Av_inv_high <- solve(Av_high)
  X4_high_scaled <- scale_high * (tau_sq * ((C_nh_num %*% H_high_num) + (D_nh_num %*% F_high_num)))
  W_D_high <- -(Av_inv_high %*% X4_high_scaled)

  chi_t <- chi_mask_1d(grid, N_H = N_H, wtg = wtg_val, hydrostatic_scale_m = hydrostatic_scale_m)
  chi_num <- as.numeric(chi_t)

  # Mode-0 special operator when wtg != 0 (fractional chi_00)
  chi_00 <- chi_num[1L]
  F_00 <- chi_00 * F_low_num + (1.0 - chi_00) * F_high_num
  H_00 <- chi_00 * H_low_num + (1.0 - chi_00) * H_high_num
  X3_00_raw <- eye_Kp1 - tau_sq * (
    (1.0 - chi_00) * (C_nh_num %*% G_nh_num) + (D_nh_num %*% E_nh_num)
  )
  scale_00 <- 1.0 / diag(X3_00_raw)
  Av_00 <- scale_00 * X3_00_raw
  Av_inv_00 <- solve(Av_00)
  X4_00_scaled <- scale_00 * (
    tau_sq * ((1.0 - chi_00) * (C_nh_num %*% H_00) + (D_nh_num %*% F_00))
  )
  W_D_00 <- -(Av_inv_00 %*% X4_00_scaled)

  # Assemble per-mode arrays for M spectral modes
  Av_inv_arr <- array(0.0, dim = c(M, K + 1L, K + 1L))
  Av_scale_mat <- matrix(0.0, nrow = K + 1L, ncol = M)
  W_D_arr <- array(0.0, dim = c(M, K + 1L, K))
  F_nh_arr <- array(0.0, dim = c(M, K, K))
  H_nh_arr <- array(0.0, dim = c(M, K, K))

  for (m in seq_len(M)) {
    cm <- chi_num[m]
    if (m == 1L && wtg_val != 0.0) {
      Av_inv_arr[m, , ] <- Av_inv_00
      Av_scale_mat[, m] <- scale_00
      W_D_arr[m, , ] <- W_D_00
      F_nh_arr[m, , ] <- F_00
      H_nh_arr[m, , ] <- H_00
    } else if (cm > 0.5) {
      Av_inv_arr[m, , ] <- Av_inv_low
      Av_scale_mat[, m] <- scale_low
      W_D_arr[m, , ] <- W_D_low
      F_nh_arr[m, , ] <- F_low_num
      H_nh_arr[m, , ] <- H_low_num
    } else {
      Av_inv_arr[m, , ] <- Av_inv_high
      Av_scale_mat[, m] <- scale_high
      W_D_arr[m, , ] <- W_D_high
      F_nh_arr[m, , ] <- F_high_num
      H_nh_arr[m, , ] <- H_high_num
    }
  }

  # 2. Helmholtz matrices (invert once per unique wavenumber, then map to M modes)
  R_T0_nu <- r_dry * outer(T0_num, nu_num)
  W_helm_low <- B_hydro_num +
    r_dry * (G_num %*% (H_low_num - Q_H_num - (G_nh_num %*% W_D_low))) +
    (r_dry * T0_num) * (F_low_num - (E_nh_num %*% W_D_low))
  W_helm_high <- R_T0_nu +
    (r_dry * T0_num) * (F_high_num - (E_nh_num %*% W_D_high))

  # Compute chi for unique wavenumbers (for m >= 2 in unique list, cos/sin share chi)
  chi_unique <- numeric(n_unique)
  for (m in seq_len(M)) {
    chi_unique[grid$unique_mode_idx[m]] <- chi_num[m]
  }
  mu_unique <- grid$kh_unique_num^2

  H_inv_unique <- array(0.0, dim = c(n_unique, K, K))
  for (u_idx in seq_len(n_unique)) {
    W_u <- if (chi_unique[u_idx] > 0.5) W_helm_low else W_helm_high
    H_u <- eye_K + (tau_sq * mu_unique[u_idx]) * W_u
    H_inv_unique[u_idx, , ] <- solve(H_u)
  }

  H_inv_arr <- array(0.0, dim = c(M, K, K))
  for (m in seq_len(M)) {
    H_inv_arr[m, , ] <- H_inv_unique[grid$unique_mode_idx[m], , ]
  }

  # 3. Hyperdiffusion and Rayleigh damping
  if (enable_dissipation) {
    gamma_diff <- compute_hyperdiffusion_rates(
      grid = grid, nd_diff = nd_diff, tau_diff_sec = tau_diff_sec
    )
    gamma_diff_scalar <- gamma_diff * as.numeric(scalar_diff_ratio)
  } else {
    gamma_diff <- torch::torch_zeros(M, dtype = torch::torch_float64())
    gamma_diff_scalar <- torch::torch_zeros(M, dtype = torch::torch_float64())
  }
  gamma_diff_pi <- if (diffuse_pi) gamma_diff_scalar else torch::torch_zeros(M, dtype = torch::torch_float64())

  k_rayleigh <- if (enable_rayleigh) {
    compute_rayleigh_profile(vgrid, tau_rayleigh_sec = tau_rayleigh_sec)
  } else {
    torch::torch_zeros(K, dtype = torch::torch_float64())
  }
  if (K >= 2L) {
    kr_int <- 0.5 * (k_rayleigh[2:K] + k_rayleigh[1:(K - 1L)])
    k_rayleigh_half <- torch::torch_cat(list(k_rayleigh[1:1], kr_int, k_rayleigh[K:K]), dim = 1L)
  } else {
    k_rayleigh_half <- torch::torch_cat(list(k_rayleigh, k_rayleigh), dim = 1L)
  }

  # 4. Lateral boundary sponge (specified BC only)
  has_sponge <- (grid$bc == "specified" && tau_sponge_sec > 0.0 &&
    max(grid$sponge_weight_num) > 0.0)
  sponge_rate <- if (has_sponge) grid$sponge_weight / as.numeric(tau_sponge_sec) else NULL
  use_blend <- if (is.null(blend_boundary_tendency)) has_sponge else (isTRUE(blend_boundary_tendency) && grid$bc == "specified")
  tendency_blend_weight <- if (use_blend) (1.0 - grid$sponge_weight) else NULL

  list(
    dt = dt_val,
    dt_span = dt_span,
    tau = tau,
    alpha = alpha_val,
    N_H = N_H,
    wtg = wtg_val,
    hydrostatic_scale_m = hydrostatic_scale_m,
    T_ref = as_f64_tensor(T0_num),
    chi = chi_t,
    pi_vec = vmat$nu_vec,
    G_mat = vgrid$G_mat,
    nh_vmat = vmat,
    F_nh_m = as_f64_tensor(F_nh_arr),
    H_nh_m = as_f64_tensor(H_nh_arr),
    Av_inv_m = as_f64_tensor(Av_inv_arr),
    Av_scale_m = as_f64_tensor(Av_scale_mat),
    W_D_m = as_f64_tensor(W_D_arr),
    helmholtz_inv = as_f64_tensor(H_inv_arr),
    gamma_diff = gamma_diff,
    gamma_diff_scalar = gamma_diff_scalar,
    gamma_diff_pi = gamma_diff_pi,
    k_rayleigh = k_rayleigh,
    k_rayleigh_half = k_rayleigh_half,
    sponge_rate = sponge_rate,
    tendency_blend_weight = tendency_blend_weight,
    ra_coeff = as.numeric(ra_coeff)
  )
}

#' Advance one forward-time-weighted 2D non-hydrostatic semi-implicit step
solve_si_nh <- function(
  state_lag,
  state_cur,
  base,
  si_mats,
  grid,
  vgrid,
  subtract_base_tendency = TRUE,
  base_tend = NULL,
  lbc_ref = NULL,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  tau_val <- si_mats$tau
  inv_alpha <- 1.0 / si_mats$alpha
  dt_span <- si_mats$dt_span
  vmat <- si_mats$nh_vmat

  # 1. Explicit nonlinear perturbation tendencies at state_cur
  tend_res <- compute_nh_tendencies(
    state = state_cur,
    base = base,
    grid = grid,
    vgrid = vgrid,
    T_ref = si_mats$T_ref,
    N_H = si_mats$N_H,
    wtg = si_mats$wtg,
    subtract_base_tendency = subtract_base_tendency,
    subtract_linear = TRUE,
    base_tend = base_tend,
    tendency_blend_weight = if (is.null(lbc_ref)) si_mats$tendency_blend_weight else NULL,
    hydrostatic_scale_m = si_mats$hydrostatic_scale_m,
    gravity = gravity,
    r_dry = r_dry,
    cp_dry = cp_dry,
    vmat = vmat
  )
  tend_nl <- tend_res$tend
  diag_cur <- tend_res$diag

  # 2. Explicit RHS r_X = X^{lag} + tau * (dX/dt)_{nl}
  delta_lag <- state_lag$delta_spec * grid$div_mask$unsqueeze(1L)
  T_lag <- state_lag$T_spec
  pi_lag <- state_lag$pi_spec
  w_lag <- state_lag$w_spec
  qp_lag <- state_lag$q_prime_spec
  u_mean_lag <- state_lag$u_mean

  r_D <- delta_lag + tend_nl$delta_spec * tau_val
  r_Qs <- pi_lag + tend_nl$pi_spec * tau_val
  r_T <- T_lag + tend_nl$T_spec * tau_val
  r_w <- w_lag + tend_nl$w_spec * tau_val
  r_Qp <- qp_lag + tend_nl$q_prime_spec * tau_val

  # 3. Eliminate Q'* and T* into interface vertical velocity w0
  chi_row <- si_mats$chi$unsqueeze(1L) # (1, M)
  one_minus_chi <- 1.0 - chi_row
  rhs_w0 <- r_w + (
    one_minus_chi * torch::torch_matmul(vmat$C_nh, r_T) +
      torch::torch_matmul(vmat$D_nh, r_Qp)
  ) * tau_val
  w0 <- bmm_km(si_mats$Av_inv_m, rhs_w0 * si_mats$Av_scale_m)
  Qp0 <- r_Qp + torch::torch_matmul(vmat$E_nh, w0) * tau_val
  T0_part <- r_T + torch::torch_matmul(vmat$G_nh, w0) * tau_val

  # 4. Assemble Helmholtz RHS and solve for alpha-weighted divergence D_bar
  mu_row <- (-grid$lap)$unsqueeze(1L) # (1, M)
  T_ref_col <- si_mats$T_ref$unsqueeze(2L) # (K, 1)
  grad_term <- chi_row * torch::torch_matmul(si_mats$G_mat, T0_part) * r_dry +
    T_ref_col * r_Qs$unsqueeze(1L) * r_dry +
    T_ref_col * Qp0 * r_dry
  rhs_D <- r_D + mu_row * grad_term * tau_val

  D_bar <- bmm_km(si_mats$helmholtz_inv, rhs_D) * grid$div_mask$unsqueeze(1L)

  # 5. Back-substitute for Qs_bar, w_bar, qp_bar, T_bar_mid
  Qs_bar <- r_Qs - torch::torch_matmul(si_mats$pi_vec$unsqueeze(1L), D_bar)$squeeze(1L) * tau_val
  w_delta <- bmm_km(si_mats$W_D_m, D_bar)
  w_bar <- w0 + w_delta
  qp_bar <- Qp0 - bmm_km(si_mats$F_nh_m, D_bar) * tau_val +
    torch::torch_matmul(vmat$E_nh, w_delta) * tau_val
  T_bar_mid <- T0_part - bmm_km(si_mats$H_nh_m, D_bar) * tau_val +
    torch::torch_matmul(vmat$G_nh, w_delta) * tau_val

  # 6. Extrapolate to t + dt_span: X^{next} = X^{lag} + (1 / alpha) * (X_bar - X^{lag})
  delta_adiab <- (delta_lag + (D_bar - delta_lag) * inv_alpha) * grid$div_mask$unsqueeze(1L)
  T_adiab <- T_lag + (T_bar_mid - T_lag) * inv_alpha
  pi_adiab <- pi_lag + (Qs_bar - pi_lag) * inv_alpha
  w_adiab <- w_lag + (w_bar - w_lag) * inv_alpha
  qp_adiab <- qp_lag + (qp_bar - qp_lag) * inv_alpha
  u_mean_adiab <- if (grid$bc == "cyclic") {
    u_mean_lag + tend_nl$u_mean * dt_span
  } else {
    torch::torch_zeros_like(u_mean_lag)
  }

  # 7. Implicit horizontal spectral hyperdiffusion and upper Rayleigh damping
  denom_mom <- (si_mats$gamma_diff$unsqueeze(1L) + si_mats$k_rayleigh$unsqueeze(2L)) * dt_span + 1.0
  denom_w <- (si_mats$gamma_diff$unsqueeze(1L) + si_mats$k_rayleigh_half$unsqueeze(2L)) * dt_span + 1.0
  denom_scalar <- si_mats$gamma_diff_scalar$unsqueeze(1L) * dt_span + 1.0
  denom_pi <- si_mats$gamma_diff_pi * dt_span + 1.0
  denom_umean <- si_mats$k_rayleigh * dt_span + 1.0

  delta_next <- (delta_adiab / denom_mom) * grid$div_mask$unsqueeze(1L)
  T_next <- T_adiab / denom_scalar
  pi_next <- pi_adiab / denom_pi
  w_next <- w_adiab / denom_w
  qp_next <- qp_adiab / denom_scalar
  u_mean_next <- if (grid$bc == "cyclic") {
    u_mean_adiab / denom_umean
  } else {
    torch::torch_zeros_like(u_mean_adiab)
  }

  # 8. Optional lateral boundary sponge relaxation (specified BC only)
  if (!is.null(si_mats$sponge_rate)) {
    sponge_fac <- 1.0 / (si_mats$sponge_rate * dt_span + 1.0) # (I,)
    one_minus_fac <- 1.0 - sponge_fac
    u_g <- div_spec_to_u(delta_next, grid, u_mean = u_mean_next)
    T_g <- spec_to_grid(T_next, grid, basis = "c")
    pi_g <- spec_to_grid(pi_next, grid, basis = "c")
    w_g <- spec_to_grid(w_next, grid, basis = "c")
    qp_g <- spec_to_grid(qp_next, grid, basis = "c")

    if (!is.null(lbc_ref)) {
      u_ref <- div_spec_to_u(lbc_ref$delta_spec, grid, u_mean = lbc_ref$u_mean)
      T_ref_g <- spec_to_grid(lbc_ref$T_spec, grid, basis = "c")
      pi_ref_g <- spec_to_grid(lbc_ref$pi_spec, grid, basis = "c")
      w_ref_g <- spec_to_grid(lbc_ref$w_spec, grid, basis = "c")
      qp_ref_g <- spec_to_grid(lbc_ref$q_prime_spec, grid, basis = "c")

      u_g <- u_g * sponge_fac$unsqueeze(1L) + u_ref * one_minus_fac$unsqueeze(1L)
      T_g <- T_g * sponge_fac$unsqueeze(1L) + T_ref_g * one_minus_fac$unsqueeze(1L)
      pi_g <- pi_g * sponge_fac + pi_ref_g * one_minus_fac
      w_g <- w_g * sponge_fac$unsqueeze(1L) + w_ref_g * one_minus_fac$unsqueeze(1L)
      qp_g <- qp_g * sponge_fac$unsqueeze(1L) + qp_ref_g * one_minus_fac$unsqueeze(1L)
    } else {
      u_g <- u_g * sponge_fac$unsqueeze(1L)
      T_g <- T_g * sponge_fac$unsqueeze(1L)
      pi_g <- pi_g * sponge_fac
      w_g <- w_g * sponge_fac$unsqueeze(1L)
      qp_g <- qp_g * sponge_fac$unsqueeze(1L)
    }

    ud_next <- u_to_div_spec(u_g, grid)
    delta_next <- ud_next$delta_spec
    u_mean_next <- ud_next$u_mean
    T_next <- grid_to_spec(T_g, grid, basis = "c")
    pi_next <- grid_to_spec(pi_g, grid, basis = "c")
    w_next <- grid_to_spec(w_g, grid, basis = "c")
    qp_next <- grid_to_spec(qp_g, grid, basis = "c")
  }

  state_next <- list(
    delta_spec = delta_next,
    T_spec = T_next,
    pi_spec = pi_next,
    w_spec = w_next,
    q_prime_spec = qp_next,
    u_mean = u_mean_next
  )
  list(state = state_next, diag = diag_cur)
}

#' Apply the Robert-Asselin time filter to NHState
#'
#' Following Juang (2000, p. 2336), `pi_spec` is unfiltered by default (`filter_pi = FALSE`)
#' to preserve exact domain-mean hydrostatic mass conservation.
apply_robert_asselin_filter_nh <- function(
  state_lag,
  state_cur,
  state_next,
  ra_coeff = 0.08,
  filter_pi = FALSE
) {
  a <- as.numeric(ra_coeff)
  list(
    delta_spec = state_cur$delta_spec + (state_lag$delta_spec - 2.0 * state_cur$delta_spec + state_next$delta_spec) * a,
    T_spec = state_cur$T_spec + (state_lag$T_spec - 2.0 * state_cur$T_spec + state_next$T_spec) * a,
    pi_spec = if (filter_pi) {
      state_cur$pi_spec + (state_lag$pi_spec - 2.0 * state_cur$pi_spec + state_next$pi_spec) * a
    } else {
      state_cur$pi_spec
    },
    w_spec = state_cur$w_spec + (state_lag$w_spec - 2.0 * state_cur$w_spec + state_next$w_spec) * a,
    q_prime_spec = state_cur$q_prime_spec + (state_lag$q_prime_spec - 2.0 * state_cur$q_prime_spec + state_next$q_prime_spec) * a,
    u_mean = state_cur$u_mean + (state_lag$u_mean - 2.0 * state_cur$u_mean + state_next$u_mean) * a
  )
}

#' Initial Forward-Euler semi-implicit bootstrap step (tau = alpha * dt)
step_forward_nh <- function(
  state_0,
  base,
  si_mats_euler,
  grid,
  vgrid,
  subtract_base_tendency = TRUE,
  base_tend = NULL,
  lbc_ref = NULL,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  res <- solve_si_nh(
    state_lag = state_0,
    state_cur = state_0,
    base = base,
    si_mats = si_mats_euler,
    grid = grid,
    vgrid = vgrid,
    subtract_base_tendency = subtract_base_tendency,
    base_tend = base_tend,
    lbc_ref = lbc_ref,
    gravity = gravity,
    r_dry = r_dry,
    cp_dry = cp_dry
  )
  list(state_lag = state_0, state_cur = res$state, diag = res$diag)
}

#' Centered Leapfrog semi-implicit step (tau = 2 * alpha * dt) with Robert-Asselin filter
step_leapfrog_nh <- function(
  state_lag,
  state_cur,
  base,
  si_mats_lf,
  grid,
  vgrid,
  subtract_base_tendency = TRUE,
  base_tend = NULL,
  lbc_ref = NULL,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  res <- solve_si_nh(
    state_lag = state_lag,
    state_cur = state_cur,
    base = base,
    si_mats = si_mats_lf,
    grid = grid,
    vgrid = vgrid,
    subtract_base_tendency = subtract_base_tendency,
    base_tend = base_tend,
    lbc_ref = lbc_ref,
    gravity = gravity,
    r_dry = r_dry,
    cp_dry = cp_dry
  )
  state_cur_filtered <- apply_robert_asselin_filter_nh(
    state_lag = state_lag,
    state_cur = state_cur,
    state_next = res$state,
    ra_coeff = si_mats_lf$ra_coeff,
    filter_pi = FALSE
  )
  list(state_lag = state_cur_filtered, state_cur = res$state, diag = res$diag)
}

#' Integrate the 2D non-hydrostatic model forward `n_steps` time steps
#'
#' Fully differentiable through all `n_steps` when invoked inside autograd mode
#' (use `torch::with_no_grad({...})` for pure forward benchmark runs without
#' recording the tape).
#'
#' @param state_0 Initial `NHState`.
#' @param base `nh2d_base` background state.
#' @param grid Precomputed `nh2d_grid`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param dt Time step [s].
#' @param n_steps Number of steps to integrate (`>= 1`).
#' @param si_mats_euler Optional precomputed Euler SI matrices.
#' @param si_mats_lf Optional precomputed Leapfrog SI matrices.
#' @param save_every Optional integer step interval at which to save diagnostic snapshots.
#' @param ... Additional arguments forwarded to `build_si_matrices_nh` if SI matrices are not supplied.
#' @return Named list `(state_lag, state_cur, si_mats_euler, si_mats_lf, history)`.
integrate_nh_dynamics <- function(
  state_0,
  base,
  grid,
  vgrid,
  dt,
  n_steps,
  si_mats_euler = NULL,
  si_mats_lf = NULL,
  save_every = NULL,
  subtract_base_tendency = TRUE,
  ...
) {
  n_steps <- as.integer(n_steps)
  if (n_steps < 1L) {
    stop("n_steps must be >= 1, got ", n_steps)
  }

  if (is.null(si_mats_euler)) {
    si_mats_euler <- build_si_matrices_nh(
      grid = grid, vgrid = vgrid, dt = dt, is_forward_step = TRUE, ...
    )
  }
  if (is.null(si_mats_lf)) {
    si_mats_lf <- build_si_matrices_nh(
      grid = grid, vgrid = vgrid, dt = dt, is_forward_step = FALSE, ...
    )
  }

  history <- NULL
  if (!is.null(save_every)) {
    save_every <- as.integer(save_every)
    history <- list()
    d0 <- evaluate_full_grid_tendencies(
      state = state_0, base = base, grid = grid, vgrid = vgrid,
      N_H = si_mats_euler$N_H, wtg = si_mats_euler$wtg,
      hydrostatic_scale_m = si_mats_euler$hydrostatic_scale_m
    )$diag
    history[[1L]] <- list(step = 0L, time = 0.0, diag = d0)
  }

  step1 <- step_forward_nh(
    state_0 = state_0,
    base = base,
    si_mats_euler = si_mats_euler,
    grid = grid,
    vgrid = vgrid,
    subtract_base_tendency = subtract_base_tendency
  )
  s_lag <- step1$state_lag
  s_cur <- step1$state_cur

  if (!is.null(save_every) && (1L %% save_every == 0L)) {
    d1 <- evaluate_full_grid_tendencies(
      state = s_cur, base = base, grid = grid, vgrid = vgrid,
      N_H = si_mats_lf$N_H, wtg = si_mats_lf$wtg,
      hydrostatic_scale_m = si_mats_lf$hydrostatic_scale_m
    )$diag
    history[[length(history) + 1L]] <- list(step = 1L, time = as.numeric(dt), diag = d1)
  }

  if (n_steps >= 2L) {
    for (step in 2:n_steps) {
      res <- step_leapfrog_nh(
        state_lag = s_lag,
        state_cur = s_cur,
        base = base,
        si_mats_lf = si_mats_lf,
        grid = grid,
        vgrid = vgrid,
        subtract_base_tendency = subtract_base_tendency
      )
      s_lag <- res$state_lag
      s_cur <- res$state_cur

      if (!is.null(save_every) && (step %% save_every == 0L)) {
        dk <- evaluate_full_grid_tendencies(
          state = s_cur, base = base, grid = grid, vgrid = vgrid,
          N_H = si_mats_lf$N_H, wtg = si_mats_lf$wtg,
          hydrostatic_scale_m = si_mats_lf$hydrostatic_scale_m
        )$diag
        history[[length(history) + 1L]] <- list(
          step = step,
          time = step * as.numeric(dt),
          diag = dk
        )
      }
    }
  }

  list(
    state_lag = s_lag,
    state_cur = s_cur,
    si_mats_euler = si_mats_euler,
    si_mats_lf = si_mats_lf,
    history = history
  )
}

#' Extract plain R numeric matrices of physical diagnostic fields from an NHState
extract_diagnostics <- function(
  state,
  base,
  grid,
  vgrid,
  N_H = NULL,
  wtg = 0.0,
  p_surf_ref = 1.0e5,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  kappa <- r_dry / cp_dry
  torch::with_no_grad({
    diag <- evaluate_full_grid_tendencies(
      state = state,
      base = base,
      grid = grid,
      vgrid = vgrid,
      N_H = N_H,
      wtg = wtg,
      hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity,
      r_dry = r_dry,
      cp_dry = cp_dry
    )$diag

    u_m <- as.matrix(diag$u)
    w_m <- as.matrix(diag$w_full)
    T_m <- as.matrix(diag$T)
    T_bar_m <- as.matrix(diag$T_bar)
    T_b_m <- as.matrix(base$T_b)
    T_star_m <- T_m - T_b_m
    T_prime_m <- T_m - T_bar_m
    qp_m <- as.matrix(diag$q_prime)
    pi_v <- as.numeric(diag$pi)
    z_m <- as.matrix(diag$phi_bar) / gravity

    sf <- vgrid$sigma_full_num
    p_bar_m <- outer(sf, exp(pi_v))
    p_m <- p_bar_m * exp(qp_m)
    p_prime_m <- p_m - p_bar_m

    theta_b_m <- T_b_m * outer(sf^(-kappa), rep(1.0, grid$I))
    theta_m <- T_m * ((p_surf_ref / p_m)^kappa)
    theta_pert_m <- theta_m - theta_b_m

    list(
      u = u_m,
      w = w_m,
      T = T_m,
      T_bar = T_bar_m,
      T_star = T_star_m,
      T_prime = T_prime_m,
      q_prime = qp_m,
      p_prime = p_prime_m,
      theta = theta_m,
      theta_pert = theta_pert_m,
      z = z_m,
      pi = pi_v
    )
  })
}
