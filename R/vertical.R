# Lorenz vertical sigma-coordinate discretization and operators for nh2d
# (Lorenz 1960; Phillips 1974; Juang 2000; Enomoto et al. 2008; Enomoto & Juang 2012)
#
# Convention:
# - Full levels k = 1..K (top -> surface), half-levels k_h = 1..(K + 1).
# - 2D fields have shape (K, I) or (K + 1, I); 1D column profiles (K,) or (K + 1,)
#   are also accepted by all vertical operators.
# - All tensor-scalar arithmetic keeps the torch_tensor on the left to preserve
#   strict IEEE-754 float64 precision in torch for R.

# Internal helper: promote a 1D column tensor (K,) to 2D (K, 1)
as_col_2d <- function(x) {
  if (x$ndim == 1L) x$unsqueeze(2L) else x
}

# Internal helper: Lorenz (alpha_k, beta_k)-consistent theta-advection weights
compute_theta_vadv_weights_num <- function(sl, ds, alpha, beta, kappa) {
  K <- length(sl)
  if (K == 1L) return(list(w_up = 0, w_dn = 0))

  if (abs(kappa) < 1e-12) {
    w_dn_int <- 1 / (2 * ds[-K])
    w_up_int <- 1 / (2 * ds[-1L])
  } else {
    denom_dn <- 1 - (sl[-K] / sl[-1L])^kappa
    w_dn_int <- kappa * alpha[-K] / (ds[-K] * denom_dn)
    denom_up <- (sl[-1L] / sl[-K])^kappa - 1
    w_up_int <- kappa * beta[-1L] / (ds[-1L] * denom_up)
  }
  list(w_up = c(0, w_up_int), w_dn = c(w_dn_int, 0))
}

# Internal helper: linearized hydrostatic continuity matrix S (K + 1, K)
build_hydro_sigmadot_matrix_num <- function(vgrid) {
  K <- vgrid$K
  S_num <- matrix(0, nrow = K + 1L, ncol = K)
  if (K >= 2L) {
    sigma_frac <- (vgrid$sigma_half_num[2:K] - vgrid$sigma_half_num[1L]) / vgrid$sigma_span
    ind <- outer(2:K, seq_len(K), ">")
    S_num[2:K, ] <- outer(sigma_frac, vgrid$dsigma_num) -
      sweep(ind * 1.0, 2L, vgrid$dsigma_num, "*")
  }
  S_num
}

#' Initialize the Lorenz Vertical Sigma Grid
#'
#' Constructs Lorenz staggered half-levels (`K + 1`), full-levels (`K`),
#' hydrostatic weights (`alpha`, `beta`), upper-triangular hydrostatic matrix `G_mat`,
#' lower-triangular adiabatic conversion matrix `C_mat`, and theta-advection weights.
#'
#' @param K Integer number of vertical full layers (`K >= 1`).
#' @param sigma_half Optional numeric vector of length `K + 1` ordered from top (0)
#'   to surface (1). Defaults to uniform spacing.
#' @param sigma_full Optional numeric vector of length `K`. Defaults to the
#'   Phillips (1974) full-level placement on the Lorenz (1960) grid.
#' @param r_dry Dry-air gas constant \eqn{R_d} (default `R_DRY`).
#' @param cp_dry Specific heat at constant pressure \eqn{c_p} (default `CP_DRY`).
#' @return An `nh2d_vgrid` object of precomputed float64 tensors and numeric metadata.
#' @export
init_vertical_grid <- function(
  K,
  sigma_half = NULL,
  sigma_full = NULL,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- as.integer(K)
  if (K < 1L) stop("Number of vertical layers K must be >= 1, got ", K)

  sh_num <- if (is.null(sigma_half)) {
    seq(0, 1, length.out = K + 1L)
  } else {
    v <- as.numeric(sigma_half)
    if (length(v) != K + 1L) stop("Expected sigma_half of length ", K + 1L, ", got ", length(v))
    v
  }

  ds_num <- diff(sh_num)
  kappa <- r_dry / cp_dry

  sf_num <- if (is.null(sigma_full)) {
    num <- sh_num[-1L]^(1 + kappa) - sh_num[-(K + 1L)]^(1 + kappa)
    (num / ((1 + kappa) * ds_num))^(1 / kappa)
  } else {
    v <- as.numeric(sigma_full)
    if (length(v) != K) stop("Expected sigma_full of length ", K, ", got ", length(v))
    v
  }

  alpha_num <- log(sh_num[-1L] / sf_num)
  sh_top <- sh_num[-(K + 1L)]
  beta_num <- ifelse(sh_top == 0, 0, log(sf_num / ifelse(sh_top == 0, 1, sh_top)))

  apb <- alpha_num + beta_num
  G_num <- matrix(apb, nrow = K, ncol = K, byrow = TRUE)
  G_num[lower.tri(G_num)] <- 0
  diag(G_num) <- alpha_num

  C_num <- outer(1 / ds_num, ds_num) * t(G_num)
  c_pi_num <- (alpha_num * sh_num[-1L] + beta_num * sh_top) / ds_num
  tw <- compute_theta_vadv_weights_num(sf_num, ds_num, alpha_num, beta_num, kappa)

  sigma_half_t <- as_f64_tensor(sh_num)
  sigma_full_t <- as_f64_tensor(sf_num)
  dsigma_t <- as_f64_tensor(ds_num)
  alpha_t <- as_f64_tensor(alpha_num)
  beta_t <- as_f64_tensor(beta_num)
  c_pi_t <- as_f64_tensor(c_pi_num)
  w_up_t <- as_f64_tensor(tw$w_up)
  w_dn_t <- as_f64_tensor(tw$w_dn)

  sh_int_col <- if (K >= 2L) sigma_half_t[2:K]$unsqueeze(2L) else NULL
  sh_frac_int_col <- if (K >= 2L) as_f64_tensor(sh_num[2:K] - sh_num[1L])$unsqueeze(2L) else NULL
  ds_pair_col <- if (K >= 2L) as_f64_tensor(ds_num[-1L] + ds_num[-K])$unsqueeze(2L) else NULL
  exner_t <- sigma_full_t^kappa

  structure(
    list(
      K = K,
      sigma_half_num = sh_num,
      sigma_full_num = sf_num,
      dsigma_num = ds_num,
      alpha_num = alpha_num,
      beta_num = beta_num,
      c_pi_num = c_pi_num,
      sigma_span = sh_num[K + 1L] - sh_num[1L],
      sigma_half = sigma_half_t,
      sigma_full = sigma_full_t,
      dsigma = dsigma_t,
      alpha = alpha_t,
      beta = beta_t,
      c_pi = c_pi_t,
      G_mat = as_f64_tensor(G_num),
      C_mat = as_f64_tensor(C_num),
      theta_w_up = w_up_t,
      theta_w_dn = w_dn_t,
      sigma_full_col = sigma_full_t$unsqueeze(2L),
      dsigma_col = dsigma_t$unsqueeze(2L),
      two_dsigma_col = dsigma_t$unsqueeze(2L) * 2.0,
      alpha_col = alpha_t$unsqueeze(2L),
      beta_col = beta_t$unsqueeze(2L),
      c_pi_col = c_pi_t$unsqueeze(2L),
      theta_w_up_col = w_up_t$unsqueeze(2L),
      theta_w_dn_col = w_dn_t$unsqueeze(2L),
      exner_col = exner_t$unsqueeze(2L),
      exner_up_col = if (K >= 2L) exner_t[2:K]$unsqueeze(2L) else NULL,
      exner_dn_col = if (K >= 2L) exner_t[1:(K - 1L)]$unsqueeze(2L) else NULL,
      sigma_half_int_col = sh_int_col,
      sigma_frac_int_col = sh_frac_int_col,
      ds_pair_col = ds_pair_col,
      r_dry = r_dry,
      cp_dry = cp_dry
    ),
    class = "nh2d_vgrid"
  )
}

#' @export
print.nh2d_vgrid <- function(x, ...) {
  cat(sprintf(
    "<nh2d_vgrid> K = %d layers | sigma_half in [%.4f, %.4f] | dsigma in [%.4g, %.4g]\n",
    x$K, x$sigma_half_num[1L], x$sigma_half_num[x$K + 1L],
    min(x$dsigma_num), max(x$dsigma_num)
  ))
  invisible(x)
}

#' Lorenz Vertical Discretization Operators
#'
#' Differentiable Lorenz vertical operators for hydrostatic geopotential,
#' continuity, adiabatic pressure work, vertical advection, log-sigma
#' derivatives, and kinematic non-hydrostatic vertical velocity.
#'
#' @param vgrid Precomputed `nh2d_vgrid` from [init_vertical_grid()].
#' @param div_grid Horizontal divergence tensor `(K, I)` or `(K,)`.
#' @param v_dot_grad_pi Surface pressure advection `u * dpi/dx`, same shape as `div_grid`.
#' @param mass_div Total mass flux divergence `D + u * dpi/dx`.
#' @param T_grid Full-level temperature tensor `(K, I)` or `(K,)`.
#' @param phi_s Surface geopotential tensor `(I,)`, scalar, or `NULL`.
#' @param field Full-level variable tensor `(K, I)` or `(K,)`.
#' @param sigma_dot Half-level vertical coordinate velocity `(K + 1, I)` or `(K + 1,)`.
#' @param sigma_dot_hydro Hydrostatic half-level `sigma_dot`.
#' @param w_half Half-level geometric vertical velocity `(K + 1, I)` or `(K + 1,)`.
#' @param M_phi_full Full-level geopotential tendency + advection `dphi_bar/dt + u * dphi_bar/dx`.
#' @param T_bar_full Full-level hydrostatic temperature `(K, I)` or `(K,)`.
#' @param w_s Kinematic surface vertical velocity `(I,)` or scalar.
#' @param gravity Gravitational acceleration \eqn{g}.
#' @param r_dry Dry-air gas constant \eqn{R_d}.
#' @param cp_dry Specific heat at constant pressure \eqn{c_p}.
#' @param zeros_row Optional preallocated `(1, I)` float64 zero tensor.
#' @return A `torch_tensor` (or named list of tensors for `diagnose_ps_tend_and_sigmadot()`).
#' @name vertical_operators
#' @export
lorenz_cpi_weights <- function(vgrid) {
  vgrid$c_pi
}

#' @rdname vertical_operators
#' @export
diagnose_ps_tend_and_sigmadot <- function(div_grid, v_dot_grad_pi, vgrid, zeros_row = NULL) {
  K <- vgrid$K
  is_1d <- (div_grid$ndim == 1L)
  div_2d <- as_col_2d(div_grid)
  vg_2d <- as_col_2d(v_dot_grad_pi)
  I <- div_2d$shape[2]

  mass_div <- div_2d + vg_2d
  weighted_div <- mass_div * vgrid$dsigma_col
  col_sum <- torch_sum(weighted_div, dim = 1L) / vgrid$sigma_span
  dpi_dt <- -col_sum

  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, I)
  if (K >= 2L) {
    cum_div_int <- torch_cumsum(weighted_div, dim = 1L)[1:(K - 1L), , drop = FALSE]
    sdot_int <- vgrid$sigma_frac_int_col * col_sum$unsqueeze(1L) - cum_div_int
    sigma_dot <- torch_cat(list(z_row, sdot_int, z_row), dim = 1L)
  } else {
    sigma_dot <- torch_cat(list(z_row, z_row), dim = 1L)
  }

  if (is_1d) {
    return(list(
      dpi_dt = dpi_dt$squeeze(1L),
      sigma_dot = sigma_dot$squeeze(2L),
      mass_div = mass_div$squeeze(2L)
    ))
  }
  list(dpi_dt = dpi_dt, sigma_dot = sigma_dot, mass_div = mass_div)
}

#' @rdname vertical_operators
#' @export
diagnose_geopotential <- function(T_grid, phi_s = NULL, vgrid, r_dry = R_DRY) {
  is_1d <- (T_grid$ndim == 1L)
  T_2d <- as_col_2d(T_grid)
  phi <- (vgrid$G_mat %*% T_2d) * r_dry
  if (!is.null(phi_s)) {
    ps_t <- as_f64_tensor(phi_s)
    phi <- phi + if (ps_t$ndim == 1L) ps_t$unsqueeze(1L) else ps_t
  }
  if (is_1d) phi$squeeze(2L) else phi
}

#' @rdname vertical_operators
#' @export
diagnose_omega_over_p <- function(mass_div, v_dot_grad_pi, vgrid) {
  is_1d <- (mass_div$ndim == 1L)
  out <- as_col_2d(v_dot_grad_pi) - (vgrid$C_mat %*% as_col_2d(mass_div))
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
vertical_advection_term <- function(field, sigma_dot, vgrid, zeros_row = NULL) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- as_col_2d(field)
  sdot_2d <- as_col_2d(sigma_dot)
  if (K == 1L) {
    out <- torch_zeros_like(X_2d)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, X_2d$shape[2])
  dX_int <- X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE]
  flux_dn <- sdot_2d[2:(K + 1L), , drop = FALSE] * torch_cat(list(dX_int, z_row), dim = 1L)
  flux_up <- sdot_2d[1:K, , drop = FALSE] * torch_cat(list(z_row, dX_int), dim = 1L)
  out <- (flux_dn + flux_up) / vgrid$two_dsigma_col
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
vertical_advection_tend <- function(field, sigma_dot, vgrid, zeros_row = NULL) {
  -vertical_advection_term(field, sigma_dot, vgrid, zeros_row = zeros_row)
}

#' @rdname vertical_operators
#' @export
theta_vertical_advection_tend <- function(
  T_grid,
  sigma_dot,
  vgrid,
  r_dry = R_DRY,
  cp_dry = CP_DRY,
  zeros_row = NULL
) {
  K <- vgrid$K
  is_1d <- (T_grid$ndim == 1L)
  T_2d <- as_col_2d(T_grid)
  sdot_2d <- as_col_2d(sigma_dot)
  if (K == 1L) {
    out <- torch_zeros_like(T_2d)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  same_thermo <- abs(r_dry - vgrid$r_dry) < 1e-12 && abs(cp_dry - vgrid$cp_dry) < 1e-12
  if (same_thermo) {
    w_up_col <- vgrid$theta_w_up_col
    w_dn_col <- vgrid$theta_w_dn_col
    exner_col <- vgrid$exner_col
    exner_up_col <- vgrid$exner_up_col
    exner_dn_col <- vgrid$exner_dn_col
  } else {
    kappa <- r_dry / cp_dry
    tw <- compute_theta_vadv_weights_num(
      vgrid$sigma_full_num, vgrid$dsigma_num, vgrid$alpha_num, vgrid$beta_num, kappa
    )
    w_up_col <- as_f64_tensor(tw$w_up)$unsqueeze(2L)
    w_dn_col <- as_f64_tensor(tw$w_dn)$unsqueeze(2L)
    exner_t <- vgrid$sigma_full^kappa
    exner_col <- exner_t$unsqueeze(2L)
    exner_up_col <- exner_t[2:K]$unsqueeze(2L)
    exner_dn_col <- exner_t[1:(K - 1L)]$unsqueeze(2L)
  }

  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, T_2d$shape[2])
  theta <- T_2d / exner_col
  dtheta_int <- theta[2:K, , drop = FALSE] - theta[1:(K - 1L), , drop = FALSE]

  diff_dn <- torch_cat(list(exner_dn_col * dtheta_int, z_row), dim = 1L)
  diff_up <- torch_cat(list(z_row, exner_up_col * dtheta_int), dim = 1L)

  out <- -(
    w_dn_col * sdot_2d[2:(K + 1L), , drop = FALSE] * diff_dn +
      w_up_col * sdot_2d[1:K, , drop = FALSE] * diff_up
  )
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
half_level_vertical_advection_term <- function(w_half, sigma_dot, vgrid, zeros_row = NULL) {
  K <- vgrid$K
  is_1d <- (w_half$ndim == 1L)
  w_2d <- as_col_2d(w_half)
  sdot_2d <- as_col_2d(sigma_dot)
  if (K == 1L) {
    out <- torch_zeros_like(w_2d)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  layer_vadv <- (sdot_2d[1:K, , drop = FALSE] + sdot_2d[2:(K + 1L), , drop = FALSE]) *
    (w_2d[2:(K + 1L), , drop = FALSE] - w_2d[1:K, , drop = FALSE]) /
    vgrid$two_dsigma_col
  vadv_int <- (layer_vadv[2:K, , drop = FALSE] + layer_vadv[1:(K - 1L), , drop = FALSE]) * 0.5

  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, w_2d$shape[2])
  out <- torch_cat(list(z_row, vadv_int, z_row), dim = 1L)
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
ln_sigma_derivative_full <- function(field, vgrid, zeros_row = NULL) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- as_col_2d(field)
  if (K == 1L) {
    out <- torch_zeros_like(X_2d)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, X_2d$shape[2])
  dX_int <- vgrid$sigma_half_int_col * (X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE])
  flux_dn <- torch_cat(list(dX_int, z_row), dim = 1L)
  flux_up <- torch_cat(list(z_row, dX_int), dim = 1L)
  out <- (flux_dn + flux_up) / vgrid$two_dsigma_col
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
ln_sigma_derivative_half <- function(field, vgrid, zeros_row = NULL) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- as_col_2d(field)
  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, X_2d$shape[2])
  if (K == 1L) {
    out <- torch_cat(list(z_row, z_row), dim = 1L)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  dX_half_int <- (vgrid$sigma_half_int_col * 2.0) *
    (X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE]) /
    vgrid$ds_pair_col
  out <- torch_cat(list(z_row, dX_half_int, z_row), dim = 1L)
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
diagnose_nh_sigmadot <- function(
  w_half,
  M_phi_full,
  T_bar_full,
  vgrid,
  gravity = GRAVITY,
  r_dry = R_DRY,
  zeros_row = NULL
) {
  K <- vgrid$K
  is_1d <- (T_bar_full$ndim == 1L)
  w_2d <- as_col_2d(w_half)
  M_2d <- as_col_2d(M_phi_full)
  Tb_2d <- as_col_2d(T_bar_full)
  z_row <- if (!is.null(zeros_row) && !is_1d) zeros_row else f64_zeros(1L, Tb_2d$shape[2])
  if (K == 1L) {
    out <- torch_cat(list(z_row, z_row), dim = 1L)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  Tb_int <- (Tb_2d[2:K, , drop = FALSE] + Tb_2d[1:(K - 1L), , drop = FALSE]) * 0.5
  M_int <- (M_2d[2:K, , drop = FALSE] + M_2d[1:(K - 1L), , drop = FALSE]) * 0.5
  sdot_int <- vgrid$sigma_half_int_col *
    (-w_2d[2:K, , drop = FALSE] * gravity + M_int) / (Tb_int * r_dry)
  out <- torch_cat(list(z_row, sdot_int, z_row), dim = 1L)
  if (is_1d) out$squeeze(2L) else out
}

#' @rdname vertical_operators
#' @export
diagnose_hydrostatic_w <- function(
  sigma_dot_hydro,
  M_phi_full,
  T_bar_full,
  w_s,
  vgrid,
  gravity = GRAVITY,
  r_dry = R_DRY
) {
  K <- vgrid$K
  is_1d <- (T_bar_full$ndim == 1L)
  sdot_2d <- as_col_2d(sigma_dot_hydro)
  M_2d <- as_col_2d(M_phi_full)
  Tb_2d <- as_col_2d(T_bar_full)

  ws_t <- as_f64_tensor(w_s)
  ws_row <- if (ws_t$ndim == 0L) {
    ws_t$reshape(c(1L, 1L))$expand(c(1L, Tb_2d$shape[2]))
  } else if (ws_t$ndim == 1L) {
    ws_t$unsqueeze(1L)
  } else {
    ws_t
  }
  w_top <- M_2d[1:1, , drop = FALSE] / gravity
  if (K == 1L) {
    out <- torch_cat(list(w_top, ws_row), dim = 1L)
    return(if (is_1d) out$squeeze(2L) else out)
  }

  Tb_int <- (Tb_2d[2:K, , drop = FALSE] + Tb_2d[1:(K - 1L), , drop = FALSE]) * 0.5
  M_int <- (M_2d[2:K, , drop = FALSE] + M_2d[1:(K - 1L), , drop = FALSE]) * 0.5
  w_int <- (
    -(Tb_int * r_dry / vgrid$sigma_half_int_col) * sdot_2d[2:K, , drop = FALSE] + M_int
  ) / gravity

  out <- torch_cat(list(w_top, w_int, ws_row), dim = 1L)
  if (is_1d) out$squeeze(2L) else out
}

#' Linearized Semi-Implicit Vertical Operator Matrices
#'
#' Computes the exact Frechet linearization of the hydrostatic and Lorenz
#' non-hydrostatic vertical operators around a reference temperature profile
#' `T_ref`.
#'
#' @param T_ref Reference temperature profile (numeric scalar/vector of length `K`
#'   or `torch_tensor`).
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param gravity Gravitational acceleration \eqn{g}.
#' @param r_dry Dry-air gas constant \eqn{R_d}.
#' @param cp_dry Specific heat at constant pressure \eqn{c_p}.
#' @return Named list of float64 `torch_tensor` vertical operator matrices.
#' @name vertical_si_matrices
#' @export
compute_semi_implicit_matrices <- function(
  T_ref,
  vgrid,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  T0 <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0) == 1L) T0 <- rep(T0, K)
  if (length(T0) != K) stop("Expected T_ref of length 1 or ", K, ", got ", length(T0))

  kappa <- r_dry / cp_dry
  ds <- vgrid$dsigma_num
  nu_num <- ds / vgrid$sigma_span

  S_num <- build_hydro_sigmadot_matrix_num(vgrid)
  dT_int <- if (K >= 2L) diff(T0) else numeric(0)
  dT_dn <- c(dT_int, 0)
  dT_up <- c(0, dT_int)
  A_num <- (S_num[-1L, , drop = FALSE] * dT_dn + S_num[-(K + 1L), , drop = FALSE] * dT_up) / (2 * ds)

  C_num <- as.matrix(vgrid$C_mat$detach())
  G_num <- as.matrix(vgrid$G_mat$detach())
  tau_num <- A_num + (kappa * T0) * C_num
  B_num <- r_dry * (G_num %*% tau_num) + r_dry * outer(T0, nu_num)

  list(
    nu_vec = as_f64_tensor(nu_num),
    tau_mat = as_f64_tensor(tau_num),
    gravity_wave_mat = as_f64_tensor(B_num)
  )
}

#' @rdname vertical_si_matrices
#' @export
compute_nh_semi_implicit_matrices <- function(
  T_ref,
  vgrid,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  T0 <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0) == 1L) T0 <- rep(T0, K)

  hyd <- compute_semi_implicit_matrices(T0, vgrid, r_dry = r_dry, cp_dry = cp_dry)
  nu_num <- as.numeric(hyd$nu_vec)
  tau_num <- as.matrix(hyd$tau_mat)
  G_num <- as.matrix(vgrid$G_mat)

  si <- vgrid$sigma_half_num
  sl <- vgrid$sigma_full_num
  ds <- vgrid$dsigma_num
  alpha_num <- vgrid$alpha_num
  beta_num <- vgrid$beta_num

  cv_dry <- cp_dry - r_dry
  gamma <- cp_dry / cv_dry
  kappa <- r_dry / cp_dry

  tw <- compute_theta_vadv_weights_num(sl, ds, alpha_num, beta_num, kappa)
  if (K >= 2L) {
    exner <- sl^kappa
    dtheta0 <- diff(T0 / exner)
    h_theta_up <- c(0, -tw$w_up[-1L] * exner[-1L] * dtheta0)
    h_theta_dn <- c(-tw$w_dn[-K] * exner[-K] * dtheta0, 0)
  } else {
    h_theta_up <- 0
    h_theta_dn <- 0
  }

  C_nh <- matrix(0, nrow = K + 1L, ncol = K)
  D_nh <- matrix(0, nrow = K + 1L, ncol = K)
  sdot_w_fac <- numeric(K + 1L)

  if (K >= 2L) {
    kh <- 2:K
    T_half <- 0.5 * (T0[-1L] + T0[-K])
    d_fac <- 2 * gravity * si[kh] / (ds[-1L] + ds[-K])
    C_nh[cbind(kh, kh)] <- 0.5 * gravity / T0[-1L]
    C_nh[cbind(kh, kh - 1L)] <- 0.5 * gravity / T0[-K]
    D_nh[cbind(kh, kh)] <- d_fac
    D_nh[cbind(kh, kh - 1L)] <- -d_fac
    sdot_w_fac[kh] <- gravity * si[kh] / (r_dry * T_half)
  }

  E_nh <- matrix(0, nrow = K, ncol = K + 1L)
  G_nh <- matrix(0, nrow = K, ncol = K + 1L)
  gmsod_rt <- gamma * gravity * sl / (r_dry * T0 * ds)

  if (K >= 2L) {
    k_up <- 2:K
    e_upper <- (beta_num[k_up] / ds[k_up]) * sdot_w_fac[k_up] - gmsod_rt[k_up]
    g_upper <- kappa * T0[k_up] * e_upper - h_theta_up[k_up] * sdot_w_fac[k_up]
    E_nh[cbind(k_up, k_up)] <- e_upper
    G_nh[cbind(k_up, k_up)] <- g_upper

    k_dn <- 1:(K - 1L)
    e_lower <- (alpha_num[k_dn] / ds[k_dn]) * sdot_w_fac[k_dn + 1L] + gmsod_rt[k_dn]
    g_lower <- kappa * T0[k_dn] * e_lower - h_theta_dn[k_dn] * sdot_w_fac[k_dn + 1L]
    E_nh[cbind(k_dn, k_dn + 1L)] <- e_lower
    G_nh[cbind(k_dn, k_dn + 1L)] <- g_lower
  }

  S_mat <- build_hydro_sigmadot_matrix_num(vgrid)
  W_hyd_0 <- matrix(0, nrow = K + 1L, ncol = K)
  Phi_dot_D <- -r_dry * (G_num %*% tau_num)
  W_hyd_phi <- matrix(0, nrow = K + 1L, ncol = K)
  W_hyd_phi[1L, ] <- Phi_dot_D[1L, ] / gravity
  Sdot_phi_D <- matrix(0, nrow = K + 1L, ncol = K)

  if (K >= 2L) {
    kh <- 2:K
    T_half <- 0.5 * (T0[-1L] + T0[-K])
    W_hyd_0[kh, ] <- -(r_dry * T_half / (gravity * si[kh])) * S_mat[kh, , drop = FALSE]
    phi_dot_int <- 0.5 * (Phi_dot_D[-1L, , drop = FALSE] + Phi_dot_D[-K, , drop = FALSE])
    W_hyd_phi[kh, ] <- phi_dot_int / gravity
    Sdot_phi_D[kh, ] <- (si[kh] / (r_dry * T_half)) * phi_dot_int
  }

  c_pi_nu <- outer(vgrid$c_pi_num, nu_num)
  F_nh_high <- (E_nh %*% W_hyd_0) + gamma * (tau_num / T0)
  F_nh_low <- E_nh %*% (W_hyd_0 + W_hyd_phi)

  H_nh_high <- (kappa * T0) * (F_nh_high + c_pi_nu)
  H_nh_low <- (kappa * T0) * (F_nh_low + c_pi_nu) - (
    h_theta_up * Sdot_phi_D[-(K + 1L), , drop = FALSE] +
      h_theta_dn * Sdot_phi_D[-1L, , drop = FALSE]
  )

  list(
    nu_vec = hyd$nu_vec,
    tau_mat = hyd$tau_mat,
    gravity_wave_mat = hyd$gravity_wave_mat,
    C_nh = as_f64_tensor(C_nh),
    D_nh = as_f64_tensor(D_nh),
    E_nh = as_f64_tensor(E_nh),
    G_nh = as_f64_tensor(G_nh),
    F_nh_high = as_f64_tensor(F_nh_high),
    H_nh_high = as_f64_tensor(H_nh_high),
    F_nh_low = as_f64_tensor(F_nh_low),
    H_nh_low = as_f64_tensor(H_nh_low),
    h_theta_up = as_f64_tensor(h_theta_up),
    h_theta_dn = as_f64_tensor(h_theta_dn)
  )
}
