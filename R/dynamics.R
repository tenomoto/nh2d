# 2D (x, sigma) Non-Hydrostatic Spectral Dynamical Core for nh2d
# Implements the hydrostatic-sigma non-hydrostatic formulation
# (Juang 1992, 2000; Enomoto & Juang 2012) in base R and 64-bit torch for R.

# Internal: batched matrix-vector product (M, K_out, K_in) x (K_in, M) -> (K_out, M)
bmm_km <- function(mat_mkl, vec_lm) {
  torch_bmm(
    mat_mkl,
    vec_lm$transpose(1L, 2L)$unsqueeze(3L)
  )$squeeze(3L)$transpose(1L, 2L)
}

# Internal: broadcast scalar, (K,), or (K, I) array to (K, I) float64 tensor
broadcast_ki <- function(val, K, I) {
  t <- as_f64_tensor(val)
  if (t$ndim == 0L || (t$ndim == 1L && t$shape[1] == 1L)) {
    return(t$reshape(c(1L, 1L))$expand(c(K, I))$clone())
  }
  if (t$ndim == 1L && t$shape[1] == K) {
    return(t$unsqueeze(2L)$expand(c(K, I))$clone())
  }
  if (t$ndim == 2L && t$shape[1] == K && t$shape[2] == I) {
    return(t)
  }
  stop("Expected shape (", K, ", ", I, "), got (", paste(t$shape, collapse = ", "), ")")
}

# Internal: broadcast scalar or (I,) array to (I,) float64 tensor
broadcast_i <- function(val, I) {
  t <- as_f64_tensor(val)
  if (t$ndim == 0L) return(t$reshape(1L)$expand(I)$clone())
  if (t$ndim == 1L && t$shape[1] == 1L) return(t$expand(I)$clone())
  if (t$ndim == 1L && t$shape[1] == I) return(t)
  stop("Expected 1D tensor of length ", I, ", got (", paste(t$shape, collapse = ", "), ")")
}

# Internal: wrap 6 prognostic spectral tensors as an `nh2d_state` S3 object
new_nh2d_state <- function(delta_spec, T_spec, pi_spec, w_spec, q_prime_spec, u_mean) {
  structure(
    list(
      delta_spec = delta_spec,
      T_spec = T_spec,
      pi_spec = pi_spec,
      w_spec = w_spec,
      q_prime_spec = q_prime_spec,
      u_mean = u_mean
    ),
    class = "nh2d_state"
  )
}

# Internal: scaled vertical acoustic inverse Aw^{-1} and divergence coupling W_D
build_vertical_acoustic_block <- function(chi_val, tau_sq, C_nh, D_nh, E_nh, G_nh, F_mat, H_mat) {
  eye_Kp1 <- diag(nrow(C_nh))
  Aw_raw <- eye_Kp1 - tau_sq * ((1 - chi_val) * (C_nh %*% G_nh) + (D_nh %*% E_nh))
  scale <- 1 / diag(Aw_raw)
  Aw_inv <- solve(scale * Aw_raw)
  Bw_scaled <- scale * (-tau_sq * ((1 - chi_val) * (C_nh %*% H_mat) + (D_nh %*% F_mat)))
  list(
    Aw_inv = as_f64_tensor(Aw_inv),
    Aw_scale_col = as_f64_tensor(scale)$unsqueeze(2L),
    W_D_num = Aw_inv %*% Bw_scaled,
    W_D = as_f64_tensor(Aw_inv %*% Bw_scaled)
  )
}

# Internal: evaluate full nonlinear 2D non-hydrostatic tendencies in grid space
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
  z_row <- grid$zeros_row
  gamma <- cp_dry / (cp_dry - r_dry)
  kappa <- r_dry / cp_dry

  # 1. Reconstruct full fields X = X_b + X* and spectral x-derivatives
  u_star <- div_spec_to_u(state$delta_spec, grid, u_mean = state$u_mean)
  delta_star <- spec_to_grid(state$delta_spec * grid$div_mask_row, grid, basis = "c")
  T_star <- spec_to_grid(state$T_spec, grid, basis = "c")
  pi_star <- spec_to_grid(state$pi_spec, grid, basis = "c")
  w_star <- spec_to_grid(state$w_spec, grid, basis = "c")
  qp_star <- spec_to_grid(state$q_prime_spec, grid, basis = "c")

  u <- base$u_b + u_star
  w <- base$w_b + w_star
  T_full <- base$T_b + T_star
  pi_full <- base$pi_b + pi_star
  qp <- base$q_prime_b + qp_star

  du_dx <- base$du_b_dx + delta_star
  dT_dx <- base$dT_b_dx + spec_dx_to_grid(state$T_spec, grid)
  dpi_dx <- base$dpi_b_dx + spec_dx_to_grid(state$pi_spec, grid)
  dw_dx <- base$dw_b_dx + spec_dx_to_grid(state$w_spec, grid)
  dqp_dx <- base$dqp_b_dx + spec_dx_to_grid(state$q_prime_spec, grid)

  # 2. Hydrostatic temperature filter T = T_bar + T' and geopotential phi_bar
  filt_T <- filter_hydrostatic_temperature(
    state$T_spec, grid, N_H = N_H, space = "spec",
    wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m
  )
  T_bar <- base$T_b + spec_to_grid(filt_T$T_bar, grid, basis = "c")
  T_prime <- spec_to_grid(filt_T$T_prime, grid, basis = "c")
  dTbar_dx <- base$dT_b_dx + spec_dx_to_grid(filt_T$T_bar, grid)

  phi_bar <- diagnose_geopotential(T_bar, phi_s = base$phi_s, vgrid = vgrid, r_dry = r_dry)
  dphibar_dx <- base$dphis_dx$unsqueeze(1L) + (vgrid$G_mat %*% dTbar_dx) * r_dry

  # 3. Hydrostatic continuity (dpi/dt, sigma_dot_hydro, omega/p) and M_phi
  u_dpi_dx <- u * dpi_dx$unsqueeze(1L)
  cont <- diagnose_ps_tend_and_sigmadot(du_dx, u_dpi_dx, vgrid, zeros_row = z_row)
  dpi_dt <- cont$dpi_dt
  sigma_dot_hydro <- cont$sigma_dot
  omega_over_p <- diagnose_omega_over_p(cont$mass_div, u_dpi_dx, vgrid)

  dTbar_dt_raw <- -u * dTbar_dx -
    vertical_advection_term(T_bar, sigma_dot_hydro, vgrid, zeros_row = z_row) +
    T_bar * omega_over_p * kappa
  dTbar_dt_raw_spec <- grid_to_spec(dTbar_dt_raw, grid, basis = "c")
  dTbar_dt_spec <- filter_hydrostatic_temperature(
    dTbar_dt_raw_spec, grid, N_H = N_H, space = "spec",
    wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m
  )$T_bar
  dTbar_dt_hydro <- spec_to_grid(dTbar_dt_spec, grid, basis = "c")
  dTbar_dt_diff <- spec_to_grid(dTbar_dt_spec - dTbar_dt_raw_spec, grid, basis = "c")
  M_phi <- (vgrid$G_mat %*% dTbar_dt_hydro) * r_dry + u * dphibar_dx

  # 4. Non-hydrostatic kinematics (w_eff, sigma_dot, dw_nh, dsdot)
  w_s <- (u[K, ] * base$dphis_dx) / gravity
  w_top <- M_phi[1:1, , drop = FALSE] / gravity
  w_eff <- if (K >= 2L) {
    torch_cat(list(w_top, w[2:K, , drop = FALSE], w_s$unsqueeze(1L)), dim = 1L)
  } else {
    torch_cat(list(w_top, w_s$unsqueeze(1L)), dim = 1L)
  }

  sigma_dot <- diagnose_nh_sigmadot(
    w_eff, M_phi, T_bar, vgrid, gravity = gravity, r_dry = r_dry, zeros_row = z_row
  )
  w_hydro <- diagnose_hydrostatic_w(
    sigma_dot_hydro, M_phi, T_bar, w_s, vgrid, gravity = gravity, r_dry = r_dry
  )
  dw_nh <- w_eff - w_hydro
  dsdot <- sigma_dot - sigma_dot_hydro

  # 5. Vertical ln(sigma) derivatives, 3D divergence D_3, and coupling factors N, N_half
  dqp_dlns_full <- ln_sigma_derivative_full(qp, vgrid, zeros_row = z_row)
  dqp_dlns_half <- ln_sigma_derivative_half(qp, vgrid, zeros_row = z_row)

  dw_nh_dsigma <- (dw_nh[2:(K + 1L), , drop = FALSE] - dw_nh[1:K, , drop = FALSE]) / vgrid$dsigma_col
  D3_hydro <- -(omega_over_p / gamma) + (dTbar_dt_diff / T_bar)
  D3 <- D3_hydro - (vgrid$sigma_full_col * dw_nh_dsigma * gravity) / (T_bar * r_dry)

  T_ratio <- T_prime / T_bar
  N_factor <- T_ratio + dqp_dlns_full + T_ratio * dqp_dlns_full
  T_ratio_half <- if (K >= 2L) {
    T_ratio_int <- (T_ratio[2:K, , drop = FALSE] + T_ratio[1:(K - 1L), , drop = FALSE]) * 0.5
    torch_cat(list(z_row, T_ratio_int, z_row), dim = 1L)
  } else {
    torch_cat(list(z_row, z_row), dim = 1L)
  }
  N_half <- T_ratio_half + dqp_dlns_half + T_ratio_half * dqp_dlns_half

  # 6a. Horizontal momentum tendency: du/dt
  du_dt <- -u * du_dx -
    vertical_advection_term(u, sigma_dot, vgrid, zeros_row = z_row) -
    T_full * (dpi_dx$unsqueeze(1L) + dqp_dx) * r_dry -
    (N_factor + 1.0) * dphibar_dx

  # 6b. Thermodynamic tendency (theta-conserving): dT/dt
  dsdot_over_sigma <- (
    vgrid$alpha_col * dsdot[2:(K + 1L), , drop = FALSE] +
      vgrid$beta_col * dsdot[1:K, , drop = FALSE]
  ) / vgrid$dsigma_col
  dqp_comp <- (vgrid$sigma_full_col * dw_nh_dsigma * (gamma * gravity)) / (T_bar * r_dry) -
    (dTbar_dt_diff / T_bar) * gamma -
    dsdot_over_sigma
  p_work_nh <- dqp_comp + vgrid$c_pi_col * dpi_dt$unsqueeze(1L) + u_dpi_dx
  dT_dt <- -u * dT_dx +
    theta_vertical_advection_tend(
      T_full, sigma_dot, vgrid, r_dry = r_dry, cp_dry = cp_dry, zeros_row = z_row
    ) +
    T_full * p_work_nh * kappa

  # 6c. Half-level vertical velocity tendency: dw/dt
  hadv_w <- if (K >= 2L) {
    u_half_int <- (u[2:K, , drop = FALSE] + u[1:(K - 1L), , drop = FALSE]) * 0.5
    torch_cat(list(z_row, u_half_int * dw_dx[2:K, , drop = FALSE], z_row), dim = 1L)
  } else {
    torch_cat(list(z_row, z_row), dim = 1L)
  }
  vadv_w <- half_level_vertical_advection_term(w_eff, sigma_dot, vgrid, zeros_row = z_row)
  dw_dt_int <- (-hadv_w - vadv_w + N_half * gravity)[1:K, , drop = FALSE]
  dw_s_dt <- (du_dt[K, ] * base$dphis_dx) / gravity
  dw_dt <- torch_cat(list(dw_dt_int, dw_s_dt$unsqueeze(1L)), dim = 1L)

  # 6d. Non-hydrostatic log-pressure tendency: dQ'/dt
  dqp_dt <- dqp_comp - u * dqp_dx -
    vertical_advection_term(qp, sigma_dot, vgrid, zeros_row = z_row)

  w_full <- (w_eff[1:K, , drop = FALSE] + w_eff[2:(K + 1L), , drop = FALSE]) * 0.5

  list(
    tend = list(
      du_dt = du_dt,
      dT_dt = dT_dt,
      dpi_dt = dpi_dt,
      dw_dt = dw_dt,
      dqp_dt = dqp_dt
    ),
    diag = list(
      u = u, w = w_eff, w_full = w_full, T = T_full, pi = pi_full, q_prime = qp,
      u_star = u_star, T_star = T_star, pi_star = pi_star,
      T_bar = T_bar, T_prime = T_prime, delta = du_dx, phi_bar = phi_bar,
      w_s = w_s, D3 = D3, N_factor = N_factor, N_half = N_half,
      dpi_dt = dpi_dt, sigma_dot = sigma_dot, sigma_dot_hydro = sigma_dot_hydro,
      omega_over_p = omega_over_p
    )
  )
}

#' Compute Upper-Atmosphere Rayleigh Friction Profile
#'
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param tau_rayleigh_sec Damping timescale in seconds at the model top (0 disables).
#' @param sigma_sponge Upper sigma threshold below which Rayleigh friction acts.
#' @return Length-`K` float64 `torch_tensor` of damping rates \eqn{\mathrm{s}^{-1}}.
#' @export
compute_rayleigh_profile <- function(vgrid, tau_rayleigh_sec = 0.0, sigma_sponge = 0.05) {
  K <- vgrid$K
  if (is.null(tau_rayleigh_sec) || tau_rayleigh_sec <= 0) {
    return(f64_zeros(K))
  }
  sf <- vgrid$sigma_full_num
  k_num <- ifelse(
    sf < sigma_sponge,
    (sin(0.5 * pi * (sigma_sponge - sf) / sigma_sponge)^2) / as.numeric(tau_rayleigh_sec),
    0
  )
  as_f64_tensor(k_num)
}

#' Construct a 2D Background State (`nh2d_base`)
#'
#' Initializes the background fields \eqn{X_b(\sigma, x)} and precomputes their
#' horizontal finite-difference gradients.
#'
#' @param grid Precomputed `nh2d_grid`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param T_b Base temperature in K (scalar, length-`K` profile, or `(K, I)` array).
#' @param pi_b Base surface log-pressure `ln(p_s)` (scalar or length-`I`). Defaults to `log(p_surf_ref)`.
#' @param p_surf_ref Reference surface pressure in Pa (default `1e5`).
#' @param u_b Base horizontal wind in m/s.
#' @param w_b Base interface vertical velocity in m/s.
#' @param q_prime_b Base non-hydrostatic log-pressure perturbation.
#' @param phi_s Surface geopotential in m\eqn{^2}/s\eqn{^2}.
#' @return An `nh2d_base` object.
#' @export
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
  pi_b_t <- if (is.null(pi_b)) f64_full(c(I), log(as.numeric(p_surf_ref))) else broadcast_i(pi_b, I)
  phi_s_t <- broadcast_i(phi_s, I)

  du_b_dx <- centered_grid_dx(u_b_t, grid)
  dw_b_dx <- centered_grid_dx(w_b_t, grid)
  dT_b_dx <- centered_grid_dx(T_b_t, grid)
  dqp_b_dx <- centered_grid_dx(qp_b_t, grid)
  dpi_b_dx <- centered_grid_dx(pi_b_t, grid)
  dphis_dx <- centered_grid_dx(phi_s_t, grid)

  is_resting_uniform <- all(vapply(
    list(u_b_t, w_b_t, qp_b_t, dT_b_dx, dpi_b_dx, dphis_dx),
    function(z) as.numeric(z$detach()$abs()$max()) == 0,
    logical(1)
  ))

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

#' @export
print.nh2d_base <- function(x, ...) {
  cat(sprintf(
    "<nh2d_base> shape = (%d, %d) | resting_uniform = %s | T_b in [%.2f, %.2f] K\n",
    x$T_b$shape[1], x$T_b$shape[2], x$is_resting_uniform,
    as.numeric(x$T_b$min()), as.numeric(x$T_b$max())
  ))
  invisible(x)
}

#' Construct a Prognostic 2D Spectral State (`nh2d_state`)
#'
#' Initializes prognostic perturbation fields `(delta_spec, T_spec, pi_spec,
#' w_spec, q_prime_spec, u_mean)` from grid-space or spectral-space inputs.
#'
#' @param grid Precomputed `nh2d_grid`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param u_star Optional grid-space horizontal wind perturbation `(K, I)`.
#' @param T_star Optional grid-space temperature perturbation `(K, I)`.
#' @param pi_star Optional grid-space surface log-pressure perturbation `(I,)`.
#' @param w_star Optional grid-space half-level vertical velocity perturbation `(K + 1, I)`.
#' @param q_prime_star Optional grid-space NH log-pressure perturbation `(K, I)`.
#' @param delta_spec,T_spec,pi_spec,w_spec,q_prime_spec,u_mean Optional direct spectral inputs.
#' @return An `nh2d_state` object.
#' @export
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

  ud <- if (!is.null(u_star) && (is.null(delta_spec) || is.null(u_mean))) {
    u_to_div_spec(broadcast_ki(u_star, K, I), grid)
  } else {
    NULL
  }

  delta_sp <- if (!is.null(delta_spec)) {
    as_f64_tensor(delta_spec) * grid$div_mask_row
  } else if (!is.null(ud)) {
    ud$delta_spec
  } else {
    f64_zeros(K, M)
  }

  u_m <- if (grid$bc == "specified") {
    f64_zeros(K)
  } else if (!is.null(u_mean)) {
    as_f64_tensor(u_mean)
  } else if (!is.null(ud)) {
    ud$u_mean
  } else {
    f64_zeros(K)
  }

  T_sp <- if (!is.null(T_spec)) {
    as_f64_tensor(T_spec)
  } else if (!is.null(T_star)) {
    grid_to_spec(broadcast_ki(T_star, K, I), grid, basis = "c")
  } else {
    f64_zeros(K, M)
  }

  pi_sp <- if (!is.null(pi_spec)) {
    as_f64_tensor(pi_spec)
  } else if (!is.null(pi_star)) {
    grid_to_spec(broadcast_i(pi_star, I), grid, basis = "c")
  } else {
    f64_zeros(M)
  }

  w_sp <- if (!is.null(w_spec)) {
    as_f64_tensor(w_spec)
  } else if (!is.null(w_star)) {
    grid_to_spec(broadcast_ki(w_star, K + 1L, I), grid, basis = "c")
  } else {
    f64_zeros(K + 1L, M)
  }

  qp_sp <- if (!is.null(q_prime_spec)) {
    as_f64_tensor(q_prime_spec)
  } else if (!is.null(q_prime_star)) {
    grid_to_spec(broadcast_ki(q_prime_star, K, I), grid, basis = "c")
  } else {
    f64_zeros(K, M)
  }

  new_nh2d_state(delta_sp, T_sp, pi_sp, w_sp, qp_sp, u_m)
}

#' @export
print.nh2d_state <- function(x, ...) {
  cat(sprintf(
    "<nh2d_state> K = %d, M = %d | ||D*||=%.3e, ||T*||=%.3e, ||pi*||=%.3e, ||w*||=%.3e, ||Q'*||=%.3e\n",
    x$T_spec$shape[1], x$T_spec$shape[2],
    as.numeric(x$delta_spec$detach()$norm()),
    as.numeric(x$T_spec$detach()$norm()),
    as.numeric(x$pi_spec$detach()$norm()),
    as.numeric(x$w_spec$detach()$norm()),
    as.numeric(x$q_prime_spec$detach()$norm())
  ))
  invisible(x)
}

#' Non-Hydrostatic Tendencies, Semi-Implicit Solver, and Time Integration
#'
#' Core dynamical tendencies, forward-time-weighted semi-implicit acoustic/gravity-wave
#' solver, Robert-Asselin time filter, time-stepping drivers, and diagnostic extraction.
#'
#' @param state,state_0,state_lag,state_cur,state_next Prognostic `nh2d_state` objects.
#' @param base Background `nh2d_base` object from [init_base_state()].
#' @param grid Precomputed `nh2d_grid` from [init_horizontal_grid()].
#' @param vgrid Precomputed `nh2d_vgrid` from [init_vertical_grid()].
#' @param dt Time step in seconds.
#' @param n_steps Integer number of time steps (`>= 1`).
#' @param T_ref Reference temperature profile (scalar or length-`K`) for SI linearization.
#' @param N_H Hydrostatic cutoff wavenumber (`-1`, `0`, positive integer, or `NULL`).
#' @param wtg Base-state weight in `[0, 1]` on horizontal mean mode (`m = 0`).
#' @param alpha Forward-time semi-implicit weight (default `0.8`).
#' @param is_forward_step Logical; `TRUE` for Euler bootstrap (`dt_span = dt`),
#'   `FALSE` for Leapfrog (`dt_span = 2 * dt`).
#' @param ra_coeff Robert-Asselin time filter coefficient (default `0.08`).
#' @param filter_pi Logical; whether to apply the Robert-Asselin filter to `pi_spec`
#'   (default `FALSE` to conserve hydrostatic mass).
#' @param nd_diff Even hyperdiffusion order (`>= 2`).
#' @param enable_dissipation Logical; enable implicit spectral hyperdiffusion.
#' @param tau_diff_sec Hyperdiffusion e-folding timescale in seconds.
#' @param scalar_diff_ratio Ratio of scalar-to-momentum hyperdiffusion rate.
#' @param diffuse_pi Logical; apply scalar hyperdiffusion to `pi_spec`.
#' @param enable_rayleigh Logical; enable upper-atmosphere Rayleigh damping.
#' @param tau_rayleigh_sec Top Rayleigh damping timescale in seconds.
#' @param tau_sponge_sec Lateral sponge relaxation timescale in seconds (`specified` BC).
#' @param blend_boundary_tendency Optional logical to blend tendencies in the lateral sponge.
#' @param subtract_base_tendency Logical; subtract base-state tendencies.
#' @param subtract_linear Logical; subtract linearized SI tendencies `L(X*)`.
#' @param base_tend Optional precomputed base-state tendency object.
#' @param tendency_blend_weight Optional `(I,)` tensor weighting grid tendencies.
#' @param lbc_ref Optional reference `nh2d_state` for lateral sponge relaxation.
#' @param si_mats,si_mats_euler,si_mats_lf Precomputed `nh2d_si` objects from `build_si_matrices_nh()`.
#' @param save_every Optional integer interval for recording diagnostic snapshots.
#' @param p_surf_ref Reference surface pressure in Pa for potential temperature diagnostics.
#' @param hydrostatic_scale_m Physical half-wavelength cutoff in metres when `N_H` is `NULL`.
#' @param gravity,r_dry,cp_dry Physical constants.
#' @param vmat Optional precomputed vertical SI matrices from [compute_nh_semi_implicit_matrices()].
#' @param ... Additional arguments forwarded to `build_si_matrices_nh()`.
#' @return An `nh2d_state`, `nh2d_si`, or named list of states and diagnostics.
#' @name nh2d_dynamics
#' @export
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

  delta_sp <- state$delta_spec * grid$div_mask_row
  T_sp <- state$T_spec
  pi_sp <- state$pi_spec
  w_sp <- state$w_spec
  qp_sp <- state$q_prime_spec

  chi_row <- chi_mask_1d(grid, N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m)$unsqueeze(1L)
  one_minus_chi <- chi_row$neg() + 1.0
  T_bar_sp <- T_sp * chi_row
  T_prime_sp <- T_sp - T_bar_sp

  pi_lin <- -(vmat$nu_vec %*% delta_sp)

  T_ref_col <- T_ref_t$unsqueeze(2L)
  phi_bar_lin <- (vgrid$G_mat %*% T_bar_sp) * r_dry
  rt0_p <- T_ref_col * (pi_sp$unsqueeze(1L) + qp_sp) * r_dry
  delta_lin <- (grid$mu_row * (phi_bar_lin + rt0_p)) * grid$div_mask_row

  w_lin <- (vmat$C_nh %*% T_prime_sp) + (vmat$D_nh %*% qp_sp)

  F_D <- (vmat$F_nh_low %*% delta_sp) * chi_row + (vmat$F_nh_high %*% delta_sp) * one_minus_chi
  qp_lin <- -F_D + (vmat$E_nh %*% w_sp)

  H_D <- (vmat$H_nh_low %*% delta_sp) * chi_row + (vmat$H_nh_high %*% delta_sp) * one_minus_chi
  T_lin <- -H_D + (vmat$G_nh %*% w_sp)

  new_nh2d_state(delta_lin, T_lin, pi_lin, w_lin, qp_lin, f64_zeros(K))
}

#' @rdname nh2d_dynamics
#' @export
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
    state = state, base = base, grid = grid, vgrid = vgrid,
    N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m,
    gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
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
    ev_b <- evaluate_full_grid_tendencies(
      state = init_nh_state(grid, vgrid), base = base, grid = grid, vgrid = vgrid,
      N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
    )
    du_dt <- du_dt - ev_b$tend$du_dt
    dT_dt <- dT_dt - ev_b$tend$dT_dt
    dpi_dt <- dpi_dt - ev_b$tend$dpi_dt
    dw_dt <- dw_dt - ev_b$tend$dw_dt
    dqp_dt <- dqp_dt - ev_b$tend$dqp_dt
  }

  if (!is.null(tendency_blend_weight)) {
    bw <- tendency_blend_weight
    bw_row <- bw$unsqueeze(1L)
    du_dt <- du_dt * bw_row
    dT_dt <- dT_dt * bw_row
    dpi_dt <- dpi_dt * bw
    dw_dt <- dw_dt * bw_row
    dqp_dt <- dqp_dt * bw_row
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
      state = state, grid = grid, vgrid = vgrid, T_ref = T_ref,
      N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity, r_dry = r_dry, cp_dry = cp_dry, vmat = vmat
    )
    delta_t <- (delta_t - lin$delta_spec) * grid$div_mask_row
    T_t <- T_t - lin$T_spec
    pi_t <- pi_t - lin$pi_spec
    w_t <- w_t - lin$w_spec
    qp_t <- qp_t - lin$q_prime_spec
  }

  list(
    tend = new_nh2d_state(delta_t, T_t, pi_t, w_t, qp_t, u_mean_t),
    diag = ev$diag
  )
}

#' @rdname nh2d_dynamics
#' @export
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
  T0 <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0) == 1L) T0 <- rep(T0, K)

  dt_val <- as.numeric(dt)
  alpha_val <- as.numeric(alpha)
  wtg_val <- as.numeric(wtg)
  dt_span <- if (is_forward_step) dt_val else (2 * dt_val)
  tau <- alpha_val * dt_span
  tau_sq <- tau * tau

  vmat <- compute_nh_semi_implicit_matrices(
    T0, vgrid, gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
  )
  nu_num <- as.numeric(vmat$nu_vec)
  tau_H_num <- as.matrix(vmat$tau_mat)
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

  blk_low <- build_vertical_acoustic_block(1, tau_sq, C_nh_num, D_nh_num, E_nh_num, G_nh_num, F_low_num, H_low_num)
  blk_high <- build_vertical_acoustic_block(0, tau_sq, C_nh_num, D_nh_num, E_nh_num, G_nh_num, F_high_num, H_high_num)

  chi_t <- chi_mask_1d(grid, N_H = N_H, wtg = wtg_val, hydrostatic_scale_m = hydrostatic_scale_m)
  chi_num <- as.numeric(chi_t)
  chi_00 <- chi_num[1L]
  blk_00 <- if (chi_00 > 0 && chi_00 < 1) {
    F_00 <- chi_00 * F_low_num + (1 - chi_00) * F_high_num
    H_00 <- chi_00 * H_low_num + (1 - chi_00) * H_high_num
    build_vertical_acoustic_block(chi_00, tau_sq, C_nh_num, D_nh_num, E_nh_num, G_nh_num, F_00, H_00)
  } else if (chi_00 > 0.5) {
    blk_low
  } else {
    blk_high
  }

  chi_rest <- chi_num[-1L]
  chi_mode <- if (all(chi_num == 0)) {
    "all_high"
  } else if (all(chi_num == 1)) {
    "all_low"
  } else if (all(chi_rest == 0)) {
    "mode0_only"
  } else {
    "mixed"
  }

  R_T0_nu <- r_dry * outer(T0, nu_num)
  W_helm_low <- B_hydro_num +
    r_dry * (G_num %*% (H_low_num - tau_H_num - (G_nh_num %*% blk_low$W_D_num))) +
    (r_dry * T0) * (F_low_num - (E_nh_num %*% blk_low$W_D_num))
  W_helm_high <- R_T0_nu +
    (r_dry * T0) * (F_high_num - (E_nh_num %*% blk_high$W_D_num))

  chi_unique <- numeric(n_unique)
  chi_unique[grid$unique_mode_idx] <- chi_num
  mu_unique <- grid$kh_unique_num^2
  eye_K <- diag(K)

  H_inv_unique <- array(0, dim = c(n_unique, K, K))
  for (u_idx in seq_len(n_unique)) {
    W_u <- if (chi_unique[u_idx] > 0.5) W_helm_low else W_helm_high
    H_inv_unique[u_idx, , ] <- solve(eye_K + (tau_sq * mu_unique[u_idx]) * W_u)
  }
  H_inv_arr <- H_inv_unique[grid$unique_mode_idx, , , drop = FALSE]

  gamma_diff <- if (enable_dissipation) {
    compute_hyperdiffusion_rates(grid = grid, nd_diff = nd_diff, tau_diff_sec = tau_diff_sec)
  } else {
    f64_zeros(M)
  }
  gamma_diff_scalar <- gamma_diff * as.numeric(scalar_diff_ratio)
  gamma_diff_pi <- if (diffuse_pi) gamma_diff_scalar else f64_zeros(M)

  k_rayleigh <- if (enable_rayleigh) {
    compute_rayleigh_profile(vgrid, tau_rayleigh_sec = tau_rayleigh_sec)
  } else {
    f64_zeros(K)
  }
  k_rayleigh_half <- if (K >= 2L) {
    kr_int <- (k_rayleigh[2:K] + k_rayleigh[1:(K - 1L)]) * 0.5
    torch_cat(list(k_rayleigh[1:1], kr_int, k_rayleigh[K:K]), dim = 1L)
  } else {
    torch_cat(list(k_rayleigh, k_rayleigh), dim = 1L)
  }

  inv_denom_mom <- torch_reciprocal((gamma_diff$unsqueeze(1L) + k_rayleigh$unsqueeze(2L)) * dt_span + 1.0)
  inv_denom_w <- torch_reciprocal((gamma_diff$unsqueeze(1L) + k_rayleigh_half$unsqueeze(2L)) * dt_span + 1.0)
  inv_denom_scalar <- torch_reciprocal(gamma_diff_scalar$unsqueeze(1L) * dt_span + 1.0)
  inv_denom_pi <- torch_reciprocal(gamma_diff_pi * dt_span + 1.0)
  inv_denom_umean <- torch_reciprocal(k_rayleigh * dt_span + 1.0)

  has_sponge <- (grid$bc == "specified" && tau_sponge_sec > 0 && max(grid$sponge_weight_num) > 0)
  sponge_rate <- if (has_sponge) grid$sponge_weight / as.numeric(tau_sponge_sec) else NULL
  sponge_fac <- if (has_sponge) torch_reciprocal(sponge_rate * dt_span + 1.0) else NULL
  use_blend <- if (is.null(blend_boundary_tendency)) has_sponge else (isTRUE(blend_boundary_tendency) && grid$bc == "specified")
  tendency_blend_weight <- if (use_blend) (grid$sponge_weight$neg() + 1.0) else NULL

  T_ref_t <- as_f64_tensor(T0)

  structure(
    list(
      dt = dt_val,
      dt_span = dt_span,
      tau = tau,
      alpha = alpha_val,
      inv_alpha = 1 / alpha_val,
      N_H = N_H,
      wtg = wtg_val,
      hydrostatic_scale_m = hydrostatic_scale_m,
      T_ref = T_ref_t,
      T_ref_col = T_ref_t$unsqueeze(2L),
      chi = chi_t,
      chi_row = chi_t$unsqueeze(1L),
      one_minus_chi_row = chi_t$unsqueeze(1L)$neg() + 1.0,
      chi_mode = chi_mode,
      has_fractional_chi00 = (chi_00 > 0 && chi_00 < 1),
      nu_vec = vmat$nu_vec,
      G_mat = vgrid$G_mat,
      nh_vmat = vmat,
      Aw_inv_low = blk_low$Aw_inv,
      Aw_scale_low_col = blk_low$Aw_scale_col,
      W_D_low = blk_low$W_D,
      Aw_inv_high = blk_high$Aw_inv,
      Aw_scale_high_col = blk_high$Aw_scale_col,
      W_D_high = blk_high$W_D,
      Aw_inv_00 = blk_00$Aw_inv,
      Aw_scale_00_col = blk_00$Aw_scale_col,
      helmholtz_inv = as_f64_tensor(H_inv_arr),
      inv_denom_mom = inv_denom_mom,
      inv_denom_w = inv_denom_w,
      inv_denom_scalar = inv_denom_scalar,
      inv_denom_pi = inv_denom_pi,
      inv_denom_umean = inv_denom_umean,
      sponge_rate = sponge_rate,
      sponge_fac = sponge_fac,
      tendency_blend_weight = tendency_blend_weight,
      ra_coeff = as.numeric(ra_coeff)
    ),
    class = "nh2d_si"
  )
}

#' @export
print.nh2d_si <- function(x, ...) {
  cat(sprintf(
    "<nh2d_si> dt = %.2f s (span = %.2f s, tau = %.2f s, alpha = %.2f) | chi_mode = '%s' | ra = %.3f\n",
    x$dt, x$dt_span, x$tau, x$alpha, x$chi_mode, x$ra_coeff
  ))
  invisible(x)
}

#' @rdname nh2d_dynamics
#' @export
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
  inv_alpha <- si_mats$inv_alpha
  dt_span <- si_mats$dt_span
  vmat <- si_mats$nh_vmat
  M <- grid$M

  tend_res <- compute_nh_tendencies(
    state = state_cur, base = base, grid = grid, vgrid = vgrid,
    T_ref = si_mats$T_ref, N_H = si_mats$N_H, wtg = si_mats$wtg,
    subtract_base_tendency = subtract_base_tendency,
    subtract_linear = TRUE,
    base_tend = base_tend,
    tendency_blend_weight = if (is.null(lbc_ref)) si_mats$tendency_blend_weight else NULL,
    hydrostatic_scale_m = si_mats$hydrostatic_scale_m,
    gravity = gravity, r_dry = r_dry, cp_dry = cp_dry, vmat = vmat
  )
  tend_nl <- tend_res$tend

  delta_lag <- state_lag$delta_spec * grid$div_mask_row
  T_lag <- state_lag$T_spec
  pi_lag <- state_lag$pi_spec
  w_lag <- state_lag$w_spec
  qp_lag <- state_lag$q_prime_spec
  u_mean_lag <- state_lag$u_mean

  r_D <- delta_lag + tend_nl$delta_spec * tau_val
  r_pi <- pi_lag + tend_nl$pi_spec * tau_val
  r_T <- T_lag + tend_nl$T_spec * tau_val
  r_w <- w_lag + tend_nl$w_spec * tau_val
  r_Qp <- qp_lag + tend_nl$q_prime_spec * tau_val

  chi_row <- si_mats$chi_row
  one_minus_chi <- si_mats$one_minus_chi_row
  rhs_w0 <- r_w + (one_minus_chi * (vmat$C_nh %*% r_T) + (vmat$D_nh %*% r_Qp)) * tau_val

  w0 <- switch(
    si_mats$chi_mode,
    all_high = si_mats$Aw_inv_high %*% (rhs_w0 * si_mats$Aw_scale_high_col),
    all_low = si_mats$Aw_inv_low %*% (rhs_w0 * si_mats$Aw_scale_low_col),
    mode0_only = {
      w0_hi <- si_mats$Aw_inv_high %*% (rhs_w0 * si_mats$Aw_scale_high_col)
      w0_00 <- si_mats$Aw_inv_00 %*% (rhs_w0[, 1:1, drop = FALSE] * si_mats$Aw_scale_00_col)
      torch_cat(list(w0_00, w0_hi[, 2:M, drop = FALSE]), dim = 2L)
    },
    mixed = {
      w0_bin <- (si_mats$Aw_inv_low %*% (rhs_w0 * si_mats$Aw_scale_low_col)) * chi_row +
        (si_mats$Aw_inv_high %*% (rhs_w0 * si_mats$Aw_scale_high_col)) * one_minus_chi
      if (si_mats$has_fractional_chi00) {
        w0_00 <- si_mats$Aw_inv_00 %*% (rhs_w0[, 1:1, drop = FALSE] * si_mats$Aw_scale_00_col)
        torch_cat(list(w0_00, w0_bin[, 2:M, drop = FALSE]), dim = 2L)
      } else {
        w0_bin
      }
    }
  )
  Qp0 <- r_Qp + (vmat$E_nh %*% w0) * tau_val
  T0_part <- r_T + (vmat$G_nh %*% w0) * tau_val

  grad_term <- chi_row * (si_mats$G_mat %*% T0_part) * r_dry +
    si_mats$T_ref_col * (r_pi$unsqueeze(1L) + Qp0) * r_dry
  rhs_D <- r_D + grid$mu_row * grad_term * tau_val
  D_alpha <- bmm_km(si_mats$helmholtz_inv, rhs_D) * grid$div_mask_row

  pi_alpha <- r_pi - (si_mats$nu_vec %*% D_alpha) * tau_val

  if (si_mats$chi_mode %in% c("all_high", "mode0_only")) {
    w_delta <- si_mats$W_D_high %*% D_alpha
    F_D <- vmat$F_nh_high %*% D_alpha
    H_D <- vmat$H_nh_high %*% D_alpha
  } else if (si_mats$chi_mode == "all_low") {
    w_delta <- si_mats$W_D_low %*% D_alpha
    F_D <- vmat$F_nh_low %*% D_alpha
    H_D <- vmat$H_nh_low %*% D_alpha
  } else {
    w_delta <- (si_mats$W_D_low %*% D_alpha) * chi_row + (si_mats$W_D_high %*% D_alpha) * one_minus_chi
    F_D <- (vmat$F_nh_low %*% D_alpha) * chi_row + (vmat$F_nh_high %*% D_alpha) * one_minus_chi
    H_D <- (vmat$H_nh_low %*% D_alpha) * chi_row + (vmat$H_nh_high %*% D_alpha) * one_minus_chi
  }

  w_alpha <- w0 + w_delta
  qp_alpha <- Qp0 + ((vmat$E_nh %*% w_delta) - F_D) * tau_val
  T_alpha <- T0_part + ((vmat$G_nh %*% w_delta) - H_D) * tau_val

  delta_next <- ((delta_lag + (D_alpha - delta_lag) * inv_alpha) * si_mats$inv_denom_mom) * grid$div_mask_row
  T_next <- (T_lag + (T_alpha - T_lag) * inv_alpha) * si_mats$inv_denom_scalar
  pi_next <- (pi_lag + (pi_alpha - pi_lag) * inv_alpha) * si_mats$inv_denom_pi
  w_next <- (w_lag + (w_alpha - w_lag) * inv_alpha) * si_mats$inv_denom_w
  qp_next <- (qp_lag + (qp_alpha - qp_lag) * inv_alpha) * si_mats$inv_denom_scalar
  u_mean_next <- if (grid$bc == "cyclic") {
    (u_mean_lag + tend_nl$u_mean * dt_span) * si_mats$inv_denom_umean
  } else {
    torch_zeros_like(u_mean_lag)
  }

  if (!is.null(si_mats$sponge_fac)) {
    sf <- si_mats$sponge_fac
    sf_row <- sf$unsqueeze(1L)
    u_g <- div_spec_to_u(delta_next, grid, u_mean = u_mean_next)
    T_g <- spec_to_grid(T_next, grid, basis = "c")
    pi_g <- spec_to_grid(pi_next, grid, basis = "c")
    w_g <- spec_to_grid(w_next, grid, basis = "c")
    qp_g <- spec_to_grid(qp_next, grid, basis = "c")

    if (!is.null(lbc_ref)) {
      omf <- sf$neg() + 1.0
      omf_row <- omf$unsqueeze(1L)
      u_g <- u_g * sf_row + div_spec_to_u(lbc_ref$delta_spec, grid, u_mean = lbc_ref$u_mean) * omf_row
      T_g <- T_g * sf_row + spec_to_grid(lbc_ref$T_spec, grid, basis = "c") * omf_row
      pi_g <- pi_g * sf + spec_to_grid(lbc_ref$pi_spec, grid, basis = "c") * omf
      w_g <- w_g * sf_row + spec_to_grid(lbc_ref$w_spec, grid, basis = "c") * omf_row
      qp_g <- qp_g * sf_row + spec_to_grid(lbc_ref$q_prime_spec, grid, basis = "c") * omf_row
    } else {
      u_g <- u_g * sf_row
      T_g <- T_g * sf_row
      pi_g <- pi_g * sf
      w_g <- w_g * sf_row
      qp_g <- qp_g * sf_row
    }

    ud_next <- u_to_div_spec(u_g, grid)
    delta_next <- ud_next$delta_spec
    u_mean_next <- ud_next$u_mean
    T_next <- grid_to_spec(T_g, grid, basis = "c")
    pi_next <- grid_to_spec(pi_g, grid, basis = "c")
    w_next <- grid_to_spec(w_g, grid, basis = "c")
    qp_next <- grid_to_spec(qp_g, grid, basis = "c")
  }

  list(
    state = new_nh2d_state(delta_next, T_next, pi_next, w_next, qp_next, u_mean_next),
    diag = tend_res$diag
  )
}

#' @rdname nh2d_dynamics
#' @export
apply_robert_asselin_filter_nh <- function(
  state_lag,
  state_cur,
  state_next,
  ra_coeff = 0.08,
  filter_pi = FALSE
) {
  a <- as.numeric(ra_coeff)
  filt <- function(lag, cur, nxt) cur + (lag - cur * 2.0 + nxt) * a

  new_nh2d_state(
    delta_spec = filt(state_lag$delta_spec, state_cur$delta_spec, state_next$delta_spec),
    T_spec = filt(state_lag$T_spec, state_cur$T_spec, state_next$T_spec),
    pi_spec = if (filter_pi) filt(state_lag$pi_spec, state_cur$pi_spec, state_next$pi_spec) else state_cur$pi_spec,
    w_spec = filt(state_lag$w_spec, state_cur$w_spec, state_next$w_spec),
    q_prime_spec = filt(state_lag$q_prime_spec, state_cur$q_prime_spec, state_next$q_prime_spec),
    u_mean = filt(state_lag$u_mean, state_cur$u_mean, state_next$u_mean)
  )
}

#' @rdname nh2d_dynamics
#' @export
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
    state_lag = state_0, state_cur = state_0, base = base,
    si_mats = si_mats_euler, grid = grid, vgrid = vgrid,
    subtract_base_tendency = subtract_base_tendency,
    base_tend = base_tend, lbc_ref = lbc_ref,
    gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
  )
  list(state_lag = state_0, state_cur = res$state, diag = res$diag)
}

#' @rdname nh2d_dynamics
#' @export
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
    state_lag = state_lag, state_cur = state_cur, base = base,
    si_mats = si_mats_lf, grid = grid, vgrid = vgrid,
    subtract_base_tendency = subtract_base_tendency,
    base_tend = base_tend, lbc_ref = lbc_ref,
    gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
  )
  state_cur_filtered <- apply_robert_asselin_filter_nh(
    state_lag = state_lag, state_cur = state_cur, state_next = res$state,
    ra_coeff = si_mats_lf$ra_coeff, filter_pi = FALSE
  )
  list(state_lag = state_cur_filtered, state_cur = res$state, diag = res$diag)
}

#' @rdname nh2d_dynamics
#' @export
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
  if (n_steps < 1L) stop("n_steps must be >= 1, got ", n_steps)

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

  record_diag <- function(s, si) {
    evaluate_full_grid_tendencies(
      state = s, base = base, grid = grid, vgrid = vgrid,
      N_H = si$N_H, wtg = si$wtg, hydrostatic_scale_m = si$hydrostatic_scale_m
    )$diag
  }

  history <- NULL
  if (!is.null(save_every)) {
    save_every <- as.integer(save_every)
    history <- list(list(step = 0L, time = 0, diag = record_diag(state_0, si_mats_euler)))
  }

  step1 <- step_forward_nh(
    state_0 = state_0, base = base, si_mats_euler = si_mats_euler,
    grid = grid, vgrid = vgrid, subtract_base_tendency = subtract_base_tendency
  )
  s_lag <- step1$state_lag
  s_cur <- step1$state_cur

  if (!is.null(save_every) && (1L %% save_every == 0L)) {
    history[[length(history) + 1L]] <- list(
      step = 1L, time = as.numeric(dt), diag = record_diag(s_cur, si_mats_lf)
    )
  }

  if (n_steps >= 2L) {
    for (step in seq.int(2L, n_steps)) {
      res <- step_leapfrog_nh(
        state_lag = s_lag, state_cur = s_cur, base = base,
        si_mats_lf = si_mats_lf, grid = grid, vgrid = vgrid,
        subtract_base_tendency = subtract_base_tendency
      )
      s_lag <- res$state_lag
      s_cur <- res$state_cur

      if (!is.null(save_every) && (step %% save_every == 0L)) {
        history[[length(history) + 1L]] <- list(
          step = step, time = step * as.numeric(dt), diag = record_diag(s_cur, si_mats_lf)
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

#' @rdname nh2d_dynamics
#' @export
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
  with_no_grad({
    diag <- evaluate_full_grid_tendencies(
      state = state, base = base, grid = grid, vgrid = vgrid,
      N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m,
      gravity = gravity, r_dry = r_dry, cp_dry = cp_dry
    )$diag

    T_m <- as.matrix(diag$T)
    T_bar_m <- as.matrix(diag$T_bar)
    T_b_m <- as.matrix(base$T_b)
    qp_m <- as.matrix(diag$q_prime)
    pi_v <- as.numeric(diag$pi)

    sf <- vgrid$sigma_full_num
    p_bar_m <- outer(sf, exp(pi_v))
    p_m <- p_bar_m * exp(qp_m)
    theta_m <- T_m * ((p_surf_ref / p_m)^kappa)
    theta_b_m <- T_b_m * outer(sf^(-kappa), rep(1, grid$I))

    list(
      u = as.matrix(diag$u),
      w = as.matrix(diag$w_full),
      T = T_m,
      T_bar = T_bar_m,
      T_star = T_m - T_b_m,
      T_prime = T_m - T_bar_m,
      q_prime = qp_m,
      p_prime = p_m - p_bar_m,
      theta = theta_m,
      theta_pert = theta_m - theta_b_m,
      z = as.matrix(diag$phi_bar) / gravity,
      pi = pi_v
    )
  })
}
