# Lorenz vertical sigma-coordinate discretization and operators for nh2d
# Follows the JAFES vertical discretization (Arakawa & Konor 1996;
# Juang 2000; Enomoto et al. 2008; Enomoto & Juang 2012) in 64-bit torch for R.

#' Initialize the Lorenz vertical sigma grid and hydrostatic/conversion matrices
#'
#' Levels are ordered top (`k = 1`, `sigma = 0`) to surface (`k = K`, `sigma = 1`).
#'
#' @param K Integer number of vertical full layers (`K >= 1`).
#' @param sigma_half Optional numeric vector of length `K + 1` ordered from top (0.0)
#'   to surface (1.0). Defaults to uniform spacing in `[0, 1]`.
#' @param sigma_full Optional numeric vector of length `K`. Defaults to the
#'   Arakawa & Konor (1996) / Phillips placement.
#' @param r_dry Dry-air gas constant R [J kg^-1 K^-1].
#' @param cp_dry Specific heat at constant pressure c_p [J kg^-1 K^-1].
#' @return A named list (`nh2d_vgrid`) of precomputed float64 `torch_tensor`s and numeric metadata.
init_vertical_grid <- function(
  K,
  sigma_half = NULL,
  sigma_full = NULL,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- as.integer(K)
  if (K < 1L) {
    stop("Number of vertical layers K must be >= 1, got ", K)
  }

  if (is.null(sigma_half)) {
    sh_num <- seq(0.0, 1.0, length.out = K + 1L)
  } else {
    sh_num <- as.numeric(sigma_half)
    if (length(sh_num) != K + 1L) {
      stop("Expected sigma_half of length ", K + 1L, ", got ", length(sh_num))
    }
  }

  ds_num <- sh_num[2:(K + 1L)] - sh_num[1:K]
  kappa <- r_dry / cp_dry

  if (is.null(sigma_full)) {
    num <- sh_num[2:(K + 1L)]^(1.0 + kappa) - sh_num[1:K]^(1.0 + kappa)
    den <- (1.0 + kappa) * ds_num
    sf_num <- (num / den)^(1.0 / kappa)
  } else {
    sf_num <- as.numeric(sigma_full)
    if (length(sf_num) != K) {
      stop("Expected sigma_full of length ", K, ", got ", length(sf_num))
    }
  }

  alpha_num <- log(sh_num[2:(K + 1L)] / sf_num)
  sh_lower <- sh_num[1:K]
  is_zero_top <- (sh_lower == 0.0)
  safe_lower <- ifelse(is_zero_top, 1.0, sh_lower)
  beta_num <- ifelse(is_zero_top, 0.0, log(sf_num / safe_lower))

  # Upper-triangular hydrostatic matrix G_{k,l}:
  # G_{k,k} = alpha_k, G_{k,l} = alpha_l + beta_l (l > k), 0 (l < k)
  apb <- alpha_num + beta_num
  G_num <- matrix(0.0, nrow = K, ncol = K)
  for (k in seq_len(K)) {
    G_num[k, k] <- alpha_num[k]
    if (k < K) {
      G_num[k, (k + 1L):K] <- apb[(k + 1L):K]
    }
  }

  # Lower-triangular conversion matrix C_{k,l} = (dsigma_l / dsigma_k) * G_{l,k}
  C_num <- (matrix(ds_num, nrow = K, ncol = K, byrow = TRUE) /
    matrix(ds_num, nrow = K, ncol = K, byrow = FALSE)) * t(G_num)

  # Lorenz c_pi = (C %*% 1)_k = (alpha_k * sigma_{k+1/2} + beta_k * sigma_{k-1/2}) / dsigma_k
  c_pi_num <- (alpha_num * sh_num[2:(K + 1L)] + beta_num * sh_num[1:K]) / ds_num

  # Precompute theta-advection weights (w_up, w_dn) for default kappa
  tw <- compute_theta_vadv_weights_num(sf_num, ds_num, alpha_num, beta_num, kappa)

  structure(
    list(
      K = K,
      sigma_half_num = sh_num,
      sigma_full_num = sf_num,
      dsigma_num = ds_num,
      sigma_span = sh_num[K + 1L] - sh_num[1L],
      sigma_half = as_f64_tensor(sh_num),
      sigma_full = as_f64_tensor(sf_num),
      dsigma = as_f64_tensor(ds_num),
      alpha = as_f64_tensor(alpha_num),
      beta = as_f64_tensor(beta_num),
      G_mat = as_f64_tensor(G_num),
      C_mat = as_f64_tensor(C_num),
      c_pi = as_f64_tensor(c_pi_num),
      theta_w_up = as_f64_tensor(tw$w_up),
      theta_w_dn = as_f64_tensor(tw$w_dn),
      r_dry = r_dry,
      cp_dry = cp_dry
    ),
    class = "nh2d_vgrid"
  )
}

#' Compute Lorenz (alpha_k, beta_k)-consistent theta-advection weights (numeric)
compute_theta_vadv_weights_num <- function(sl, ds, alpha, beta, kappa) {
  K <- length(sl)
  if (K == 1L) {
    return(list(w_up = 0.0, w_dn = 0.0))
  }
  if (abs(kappa) < 1e-12) {
    w_dn_int <- 1.0 / (2.0 * ds[1:(K - 1L)])
    w_up_int <- 1.0 / (2.0 * ds[2:K])
  } else {
    denom_dn <- 1.0 - (sl[1:(K - 1L)] / sl[2:K])^kappa
    w_dn_int <- kappa * alpha[1:(K - 1L)] / (ds[1:(K - 1L)] * denom_dn)
    denom_up <- (sl[2:K] / sl[1:(K - 1L)])^kappa - 1.0
    w_up_int <- kappa * beta[2:K] / (ds[2:K] * denom_up)
  }
  list(
    w_up = c(0.0, w_up_int),
    w_dn = c(w_dn_int, 0.0)
  )
}

#' Return Lorenz c_pi weights (K,) tensor
lorenz_cpi_weights <- function(vgrid) {
  vgrid$c_pi
}

#' Diagnose surface log-pressure tendency, hydrostatic half-level sigma_dot, and mass divergence
#'
#' Operates on 2D tensors `(K, I)` (or 1D column `(K,)`).
#'
#' @param div_grid Horizontal divergence D_k, shape `(K, I)` or `(K,)`.
#' @param v_dot_grad_pi Advection u_k * d(pi)/dx, same shape as `div_grid`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @return Named list `(dpi_dt, sigma_dot, mass_div)`.
diagnose_ps_tend_and_sigmadot <- function(div_grid, v_dot_grad_pi, vgrid) {
  K <- vgrid$K
  is_1d <- (div_grid$ndim == 1L)
  if (is_1d) {
    div_2d <- div_grid$unsqueeze(2)
    vg_2d <- v_dot_grad_pi$unsqueeze(2)
  } else {
    div_2d <- div_grid
    vg_2d <- v_dot_grad_pi
  }

  I <- div_2d$shape[2]
  mass_div <- div_2d + vg_2d
  ds_col <- vgrid$dsigma$unsqueeze(2) # (K, 1)
  weighted_div <- mass_div * ds_col

  col_sum <- torch::torch_sum(weighted_div, dim = 1) / vgrid$sigma_span # (I,)
  dpi_dt <- -col_sum

  zeros_bc <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  if (K >= 2L) {
    cum_div_int <- torch::torch_cumsum(weighted_div, dim = 1)[1:(K - 1L), , drop = FALSE]
    sigma_frac_int <- (vgrid$sigma_half[2:K] - vgrid$sigma_half[1])$unsqueeze(2)
    sdot_int <- sigma_frac_int * col_sum$unsqueeze(1) - cum_div_int
    sigma_dot <- torch::torch_cat(list(zeros_bc, sdot_int, zeros_bc), dim = 1)
  } else {
    sigma_dot <- torch::torch_cat(list(zeros_bc, zeros_bc), dim = 1)
  }

  if (is_1d) {
    return(list(
      dpi_dt = dpi_dt$squeeze(1),
      sigma_dot = sigma_dot$squeeze(2),
      mass_div = mass_div$squeeze(2)
    ))
  }
  list(dpi_dt = dpi_dt, sigma_dot = sigma_dot, mass_div = mass_div)
}

#' Integrate the discrete hydrostatic equation for full-level geopotential Phi_k
#'
#' Phi_k = Phi_s + R * sum_{l=k}^{K} G_{k,l} T_l
#'
#' @param T_grid Full-level temperature, shape `(K, I)` or `(K,)`.
#' @param phi_s Surface geopotential, shape `(I,)` or scalar or `NULL`.
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param r_dry Dry-air gas constant R.
#' @return Full-level geopotential Phi, same shape as `T_grid`.
diagnose_geopotential <- function(T_grid, phi_s = NULL, vgrid, r_dry = R_DRY) {
  is_1d <- (T_grid$ndim == 1L)
  T_2d <- if (is_1d) T_grid$unsqueeze(2) else T_grid
  phi <- torch::torch_matmul(vgrid$G_mat, T_2d) * r_dry
  if (!is.null(phi_s)) {
    ps_t <- as_f64_tensor(phi_s)
    if (ps_t$ndim == 0L) {
      phi <- phi + ps_t
    } else if (ps_t$ndim == 1L) {
      phi <- phi + ps_t$unsqueeze(1)
    } else {
      phi <- phi + ps_t
    }
  }
  if (is_1d) phi$squeeze(2) else phi
}

#' Compute the discrete adiabatic pressure-work factor (omega / p)_k
#'
#' (omega / p)_k = u_k * d(pi)/dx - sum_{l=1}^{K} C_{k,l} D_l
diagnose_omega_over_p <- function(mass_div, v_dot_grad_pi, vgrid) {
  is_1d <- (mass_div$ndim == 1L)
  D_2d <- if (is_1d) mass_div$unsqueeze(2) else mass_div
  vg_2d <- if (is_1d) v_dot_grad_pi$unsqueeze(2) else v_dot_grad_pi
  CD <- torch::torch_matmul(vgrid$C_mat, D_2d)
  out <- vg_2d - CD
  if (is_1d) out$squeeze(2) else out
}

#' Compute energy-conserving vertical advection operator +(sigma_dot * dX/dsigma)_k
vertical_advection_term <- function(field, sigma_dot, vgrid) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- if (is_1d) field$unsqueeze(2) else field
  sdot_2d <- if (is_1d) sigma_dot$unsqueeze(2) else sigma_dot
  I <- X_2d$shape[2]

  if (K == 1L) {
    out <- torch::torch_zeros_like(X_2d)
    return(if (is_1d) out$squeeze(2) else out)
  }

  dX_int <- X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE]
  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  dX_plus <- torch::torch_cat(list(dX_int, zeros_row), dim = 1)
  dX_minus <- torch::torch_cat(list(zeros_row, dX_int), dim = 1)

  flux_plus <- sdot_2d[2:(K + 1L), , drop = FALSE] * dX_plus
  flux_minus <- sdot_2d[1:K, , drop = FALSE] * dX_minus
  out <- (flux_plus + flux_minus) / (2.0 * vgrid$dsigma$unsqueeze(2))
  if (is_1d) out$squeeze(2) else out
}

#' Compute energy-conserving vertical advection tendency -(sigma_dot * dX/dsigma)_k
vertical_advection_tend <- function(field, sigma_dot, vgrid) {
  -vertical_advection_term(field, sigma_dot, vgrid)
}

#' Compute potential-temperature-conserving vertical advection tendency
#'
#' Evaluates -sigma_dot * sigma^kappa * d(T * sigma^-kappa)/dsigma with Lorenz
#' (alpha_k, beta_k)-consistent interface weights. Vanishes identically on any
#' isentropic profile T_k = theta_0 * sigma_k^kappa.
theta_vertical_advection_tend <- function(
  T_grid,
  sigma_dot,
  vgrid,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  is_1d <- (T_grid$ndim == 1L)
  T_2d <- if (is_1d) T_grid$unsqueeze(2) else T_grid
  sdot_2d <- if (is_1d) sigma_dot$unsqueeze(2) else sigma_dot
  I <- T_2d$shape[2]

  if (K == 1L) {
    out <- torch::torch_zeros_like(T_2d)
    return(if (is_1d) out$squeeze(2) else out)
  }

  kappa <- r_dry / cp_dry
  if (abs(r_dry - vgrid$r_dry) < 1e-12 && abs(cp_dry - vgrid$cp_dry) < 1e-12) {
    w_up <- vgrid$theta_w_up$unsqueeze(2)
    w_dn <- vgrid$theta_w_dn$unsqueeze(2)
  } else {
    tw <- compute_theta_vadv_weights_num(
      vgrid$sigma_full_num,
      vgrid$dsigma_num,
      as.numeric(vgrid$alpha),
      as.numeric(vgrid$beta),
      kappa
    )
    w_up <- as_f64_tensor(tw$w_up)$unsqueeze(2)
    w_dn <- as_f64_tensor(tw$w_dn)$unsqueeze(2)
  }

  exner <- vgrid$sigma_full^kappa # (K,)
  exner_col <- exner$unsqueeze(2)
  theta <- T_2d / exner_col
  dtheta_int <- theta[2:K, , drop = FALSE] - theta[1:(K - 1L), , drop = FALSE]

  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  diff_dn <- torch::torch_cat(
    list(exner[1:(K - 1L)]$unsqueeze(2) * dtheta_int, zeros_row),
    dim = 1
  )
  diff_up <- torch::torch_cat(
    list(zeros_row, exner[2:K]$unsqueeze(2) * dtheta_int),
    dim = 1
  )

  out <- -(
    w_dn * sdot_2d[2:(K + 1L), , drop = FALSE] * diff_dn +
      w_up * sdot_2d[1:K, , drop = FALSE] * diff_up
  )
  if (is_1d) out$squeeze(2) else out
}

#' Compute interface vertical advection +(sigma_dot * dw/dsigma) on K+1 half-levels
half_level_vertical_advection_term <- function(w_half, sigma_dot, vgrid) {
  K <- vgrid$K
  is_1d <- (w_half$ndim == 1L)
  w_2d <- if (is_1d) w_half$unsqueeze(2) else w_half
  sdot_2d <- if (is_1d) sigma_dot$unsqueeze(2) else sigma_dot
  I <- w_2d$shape[2]

  if (K == 1L) {
    out <- torch::torch_zeros_like(w_2d)
    return(if (is_1d) out$squeeze(2) else out)
  }

  layer_vadv <- 0.5 *
    (sdot_2d[1:K, , drop = FALSE] + sdot_2d[2:(K + 1L), , drop = FALSE]) *
    (w_2d[2:(K + 1L), , drop = FALSE] - w_2d[1:K, , drop = FALSE]) /
    vgrid$dsigma$unsqueeze(2)

  vadv_int <- 0.5 * (
    layer_vadv[2:K, , drop = FALSE] + layer_vadv[1:(K - 1L), , drop = FALSE]
  )
  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  out <- torch::torch_cat(list(zeros_row, vadv_int, zeros_row), dim = 1)
  if (is_1d) out$squeeze(2) else out
}

#' Compute centered full-level dX / d(ln sigma) on Lorenz layers
ln_sigma_derivative_full <- function(field, vgrid) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- if (is_1d) field$unsqueeze(2) else field
  I <- X_2d$shape[2]

  if (K == 1L) {
    out <- torch::torch_zeros_like(X_2d)
    return(if (is_1d) out$squeeze(2) else out)
  }

  dX_int <- vgrid$sigma_half[2:K]$unsqueeze(2) *
    (X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE])
  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())
  flux_plus <- torch::torch_cat(list(dX_int, zeros_row), dim = 1)
  flux_minus <- torch::torch_cat(list(zeros_row, dX_int), dim = 1)
  out <- (flux_plus + flux_minus) / (2.0 * vgrid$dsigma$unsqueeze(2))
  if (is_1d) out$squeeze(2) else out
}

#' Compute interface dX / d(ln sigma) on K+1 Lorenz half-levels
ln_sigma_derivative_half <- function(field, vgrid) {
  K <- vgrid$K
  is_1d <- (field$ndim == 1L)
  X_2d <- if (is_1d) field$unsqueeze(2) else field
  I <- X_2d$shape[2]
  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())

  if (K == 1L) {
    out <- torch::torch_cat(list(zeros_row, zeros_row), dim = 1)
    return(if (is_1d) out$squeeze(2) else out)
  }

  denom <- (vgrid$dsigma[2:K] + vgrid$dsigma[1:(K - 1L)])$unsqueeze(2)
  dX_half_int <- 2.0 * vgrid$sigma_half[2:K]$unsqueeze(2) *
    (X_2d[2:K, , drop = FALSE] - X_2d[1:(K - 1L), , drop = FALSE]) / denom
  out <- torch::torch_cat(list(zeros_row, dX_half_int, zeros_row), dim = 1)
  if (is_1d) out$squeeze(2) else out
}

#' Diagnose kinematic non-hydrostatic sigma_dot on K+1 Lorenz interfaces
#'
#' At interior interfaces k_h in 2..K:
#'   sigma_dot[k_h] = (sigma_{k_h} / (R * T_bar_{k_h})) * (-g * w_{k_h} + M_{phi, k_h})
#' with exact 0.0 at top (k_h = 1) and surface (k_h = K + 1).
diagnose_nh_sigmadot <- function(
  w_half,
  M_phi_full,
  T_bar_full,
  vgrid,
  gravity = GRAVITY,
  r_dry = R_DRY
) {
  K <- vgrid$K
  is_1d <- (T_bar_full$ndim == 1L)
  w_2d <- if (is_1d) w_half$unsqueeze(2) else w_half
  M_2d <- if (is_1d) M_phi_full$unsqueeze(2) else M_phi_full
  Tb_2d <- if (is_1d) T_bar_full$unsqueeze(2) else T_bar_full
  I <- Tb_2d$shape[2]
  zeros_row <- torch::torch_zeros(c(1L, I), dtype = torch::torch_float64())

  if (K == 1L) {
    out <- torch::torch_cat(list(zeros_row, zeros_row), dim = 1)
    return(if (is_1d) out$squeeze(2) else out)
  }

  Tb_int <- 0.5 * (Tb_2d[2:K, , drop = FALSE] + Tb_2d[1:(K - 1L), , drop = FALSE])
  M_int <- 0.5 * (M_2d[2:K, , drop = FALSE] + M_2d[1:(K - 1L), , drop = FALSE])
  sdot_int <- vgrid$sigma_half[2:K]$unsqueeze(2) *
    (-w_2d[2:K, , drop = FALSE] * gravity + M_int) / (Tb_int * r_dry)
  out <- torch::torch_cat(list(zeros_row, sdot_int, zeros_row), dim = 1)
  if (is_1d) out$squeeze(2) else out
}

#' Diagnose hydrostatic vertical velocity w_hydro on K+1 Lorenz interfaces
#'
#' Exact inverse of `diagnose_nh_sigmadot` at all interior interfaces.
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
  sdot_2d <- if (is_1d) sigma_dot_hydro$unsqueeze(2) else sigma_dot_hydro
  M_2d <- if (is_1d) M_phi_full$unsqueeze(2) else M_phi_full
  Tb_2d <- if (is_1d) T_bar_full$unsqueeze(2) else T_bar_full

  ws_t <- as_f64_tensor(w_s)
  ws_row <- if (ws_t$ndim == 0L) {
    ws_t$reshape(c(1L, 1L))$expand(c(1L, Tb_2d$shape[2]))
  } else if (ws_t$ndim == 1L) {
    ws_t$unsqueeze(1)
  } else {
    ws_t
  }
  w_top <- M_2d[1:1, , drop = FALSE] / gravity

  if (K == 1L) {
    out <- torch::torch_cat(list(w_top, ws_row), dim = 1)
    return(if (is_1d) out$squeeze(2) else out)
  }

  Tb_int <- 0.5 * (Tb_2d[2:K, , drop = FALSE] + Tb_2d[1:(K - 1L), , drop = FALSE])
  M_int <- 0.5 * (M_2d[2:K, , drop = FALSE] + M_2d[1:(K - 1L), , drop = FALSE])
  w_int <- (
    -(Tb_int * r_dry / vgrid$sigma_half[2:K]$unsqueeze(2)) *
      sdot_2d[2:K, , drop = FALSE] + M_int
  ) / gravity

  out <- torch::torch_cat(list(w_top, w_int, ws_row), dim = 1)
  if (is_1d) out$squeeze(2) else out
}

#' Compute linearized hydrostatic semi-implicit vertical operator matrices
#'
#' @param T_ref Reference temperature profile (numeric vector of length `K` or scalar, or `torch_tensor`).
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param r_dry Dry-air gas constant R.
#' @param cp_dry Specific heat at constant pressure c_p.
#' @return Named list `(nu_vec, tau_mat, gravity_wave_mat)` of float64 `torch_tensor`s.
compute_semi_implicit_matrices <- function(
  T_ref,
  vgrid,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  T0_num <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0_num) == 1L) {
    T0_num <- rep(T0_num, K)
  }
  if (length(T0_num) != K) {
    stop("Expected T_ref of length 1 or ", K, ", got ", length(T0_num))
  }

  kappa <- r_dry / cp_dry
  si <- vgrid$sigma_half_num
  ds <- vgrid$dsigma_num
  sigma_span <- vgrid$sigma_span
  nu_num <- ds / sigma_span

  # S_mat (K+1, K): linearized half-level hydrostatic sigma_dot
  sigma_frac <- (si - si[1L]) / sigma_span
  S_num <- matrix(0.0, nrow = K + 1L, ncol = K)
  if (K >= 2L) {
    for (kh in 2:K) {
      ind <- as.numeric(seq_len(K) < kh)
      S_num[kh, ] <- (sigma_frac[kh] - ind) * ds
    }
  }

  # Linearized vertical advection of T_ref
  if (K >= 2L) {
    dT_int <- T0_num[2:K] - T0_num[1:(K - 1L)]
    dT_plus <- c(dT_int, 0.0)
    dT_minus <- c(0.0, dT_int)
  } else {
    dT_plus <- 0.0
    dT_minus <- 0.0
  }

  A_num <- (S_num[2:(K + 1L), , drop = FALSE] * dT_plus +
    S_num[1:K, , drop = FALSE] * dT_minus) / (2.0 * ds)

  C_num <- as.matrix(vgrid$C_mat$detach())
  G_num <- as.matrix(vgrid$G_mat$detach())
  tau_num <- A_num + (kappa * T0_num) * C_num
  B_num <- r_dry * (G_num %*% tau_num) + r_dry * outer(T0_num, nu_num)

  list(
    nu_vec = as_f64_tensor(nu_num),
    tau_mat = as_f64_tensor(tau_num),
    gravity_wave_mat = as_f64_tensor(B_num)
  )
}

#' Compute Lorenz non-hydrostatic semi-implicit vertical operator matrices
#'
#' Exact Frechet linearization of the Lorenz non-hydrostatic vertical operators
#' around `T_ref(sigma_k)`, matching `jafes.vertical.compute_nh_semi_implicit_matrices`.
#'
#' @param T_ref Reference temperature profile (length `K` or scalar).
#' @param vgrid Precomputed `nh2d_vgrid`.
#' @param gravity Gravitational acceleration g.
#' @param r_dry Dry-air gas constant R.
#' @param cp_dry Specific heat at constant pressure c_p.
#' @return Named list of float64 `torch_tensor`s.
compute_nh_semi_implicit_matrices <- function(
  T_ref,
  vgrid,
  gravity = GRAVITY,
  r_dry = R_DRY,
  cp_dry = CP_DRY
) {
  K <- vgrid$K
  T0_num <- if (inherits(T_ref, "torch_tensor")) as.numeric(T_ref$detach()) else as.numeric(T_ref)
  if (length(T0_num) == 1L) {
    T0_num <- rep(T0_num, K)
  }

  hyd <- compute_semi_implicit_matrices(T0_num, vgrid, r_dry = r_dry, cp_dry = cp_dry)
  nu_num <- as.numeric(hyd$nu_vec)
  tau_num <- as.matrix(hyd$tau_mat)
  G_num <- as.matrix(vgrid$G_mat)

  si <- vgrid$sigma_half_num
  sl <- vgrid$sigma_full_num
  ds <- vgrid$dsigma_num
  alpha_num <- as.numeric(vgrid$alpha)
  beta_num <- as.numeric(vgrid$beta)

  cv_dry <- cp_dry - r_dry
  gamma <- cp_dry / cv_dry
  kappa <- r_dry / cp_dry

  tw <- compute_theta_vadv_weights_num(sl, ds, alpha_num, beta_num, kappa)
  if (K >= 2L) {
    exner <- sl^kappa
    theta0 <- T0_num / exner
    dtheta0 <- theta0[2:K] - theta0[1:(K - 1L)]
    h_theta_up <- c(0.0, -tw$w_up[2:K] * exner[2:K] * dtheta0)
    h_theta_dn <- c(-tw$w_dn[1:(K - 1L)] * exner[1:(K - 1L)] * dtheta0, 0.0)
  } else {
    h_theta_up <- 0.0
    h_theta_dn <- 0.0
  }

  C_nh <- matrix(0.0, nrow = K + 1L, ncol = K)
  D_nh <- matrix(0.0, nrow = K + 1L, ncol = K)
  sdot_w_fac <- numeric(K + 1L)

  if (K >= 2L) {
    for (kh in 2:K) {
      C_nh[kh, kh] <- 0.5 * gravity / T0_num[kh]
      C_nh[kh, kh - 1L] <- 0.5 * gravity / T0_num[kh - 1L]
      d_fac <- 2.0 * gravity * si[kh] / (ds[kh] + ds[kh - 1L])
      D_nh[kh, kh] <- d_fac
      D_nh[kh, kh - 1L] <- -d_fac
      T_half <- 0.5 * (T0_num[kh] + T0_num[kh - 1L])
      sdot_w_fac[kh] <- gravity * si[kh] / (r_dry * T_half)
    }
  }

  E_nh <- matrix(0.0, nrow = K, ncol = K + 1L)
  G_nh <- matrix(0.0, nrow = K, ncol = K + 1L)
  gmsod_rt <- gamma * gravity * sl / (r_dry * T0_num * ds)

  if (K >= 2L) {
    for (k in 2:K) {
      e_upper <- (beta_num[k] / ds[k]) * sdot_w_fac[k] - gmsod_rt[k]
      g_upper <- kappa * T0_num[k] * e_upper - h_theta_up[k] * sdot_w_fac[k]
      E_nh[k, k] <- e_upper
      G_nh[k, k] <- g_upper
    }
    for (k in 1:(K - 1L)) {
      e_lower <- (alpha_num[k] / ds[k]) * sdot_w_fac[k + 1L] + gmsod_rt[k]
      g_lower <- kappa * T0_num[k] * e_lower - h_theta_dn[k] * sdot_w_fac[k + 1L]
      E_nh[k, k + 1L] <- e_lower
      G_nh[k, k + 1L] <- g_lower
    }
  }

  # Linearized hydrostatic vertical velocity w_hydro = (W_hyd_0 + chi * W_hyd_phi) %*% D
  sigma_span <- vgrid$sigma_span
  sigma_frac <- (si - si[1L]) / sigma_span
  S_mat <- matrix(0.0, nrow = K + 1L, ncol = K)
  W_hyd_0 <- matrix(0.0, nrow = K + 1L, ncol = K)
  if (K >= 2L) {
    for (kh in 2:K) {
      ind <- as.numeric(seq_len(K) < kh)
      S_mat[kh, ] <- (sigma_frac[kh] - ind) * ds
      T_half <- 0.5 * (T0_num[kh] + T0_num[kh - 1L])
      W_hyd_0[kh, ] <- -(r_dry * T_half / (gravity * si[kh])) * S_mat[kh, ]
    }
  }

  Phi_dot_D <- -r_dry * (G_num %*% tau_num)
  W_hyd_phi <- matrix(0.0, nrow = K + 1L, ncol = K)
  W_hyd_phi[1L, ] <- Phi_dot_D[1L, ] / gravity
  Sdot_phi_D <- matrix(0.0, nrow = K + 1L, ncol = K)
  if (K >= 2L) {
    for (kh in 2:K) {
      T_half <- 0.5 * (T0_num[kh] + T0_num[kh - 1L])
      phi_dot_int <- 0.5 * (Phi_dot_D[kh, ] + Phi_dot_D[kh - 1L, ])
      W_hyd_phi[kh, ] <- phi_dot_int / gravity
      Sdot_phi_D[kh, ] <- (si[kh] / (r_dry * T_half)) * phi_dot_int
    }
  }

  c_pi_num <- as.numeric(vgrid$c_pi)
  c_pi_nu <- outer(c_pi_num, nu_num)

  F_nh_high <- (E_nh %*% W_hyd_0) + gamma * (tau_num / T0_num)
  F_nh_low <- E_nh %*% (W_hyd_0 + W_hyd_phi)

  H_nh_high <- (kappa * T0_num) * (F_nh_high + c_pi_nu)
  H_nh_low <- (kappa * T0_num) * (F_nh_low + c_pi_nu) - (
    h_theta_up * Sdot_phi_D[1:K, , drop = FALSE] +
      h_theta_dn * Sdot_phi_D[2:(K + 1L), , drop = FALSE]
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
