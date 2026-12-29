# 2D horizontal (x) spectral grid and transforms for nh2d
# Supports two lateral boundary conditions:
#   - bc = "specified": DCT-II / DST-II perturbation basis (JAFES regional J = 1)
#       Scalars (T*, pi*, Q'*, w*, D*) in Cosine basis (dA*/dx = 0 at x = 0, Lx)
#       Zonal velocity perturbation u* in Sine basis (u* = 0 at x = 0, Lx)
#   - bc = "cyclic": Periodic orthonormal real Fourier basis
#       Modes ordered as [c_0, c_1, s_1, c_2, s_2, ..., c_{Nx}, s_{Nx}]
#       with prognostic domain-mean zonal wind u_mean (m = 0) and exact spectral
#       derivatives d/dx(c_m) = -k_m s_m, d/dx(s_m) = +k_m c_m.

#' Build orthonormal 1D DCT-II and DST-II matrices using first-quadrant angle reduction
#'
#' Exact port of `_build_dct_dst_1d` from `jafes.regional`, keeping all trig
#' evaluations in `[0, pi/2]` without large-angle pi drift.
build_dct_dst_1d_num <- function(n_max, n_pts) {
  k_vec <- 0:n_max
  two_i_p1 <- 2L * (0:(n_pts - 1L)) + 1L
  m_mod <- outer(k_vec, two_i_p1, "*") %% (4L * n_pts)

  # Cosine: fold [0, 4*n_pts) -> [0, 2*n_pts] -> [0, n_pts]
  m_c <- pmin(m_mod, 4L * n_pts - m_mod)
  sign_c <- ifelse(m_c < n_pts, 1.0, ifelse(m_c > n_pts, -1.0, 0.0))
  m_c_q1 <- pmin(m_c, 2L * n_pts - m_c)
  cos_val <- sign_c * cos((m_c_q1 * pi) / (2.0 * n_pts))

  # Sine: fold [0, 4*n_pts) -> [0, n_pts]
  sign_s <- ifelse(
    (m_mod == 0L) | (m_mod == 2L * n_pts),
    0.0,
    ifelse(m_mod < 2L * n_pts, 1.0, -1.0)
  )
  m_s <- m_mod %% (2L * n_pts)
  m_s_q1 <- pmin(m_s, 2L * n_pts - m_s)
  sin_val <- sign_s * sin((m_s_q1 * pi) / (2.0 * n_pts))

  norm_c <- sqrt(ifelse(k_vec == 0L, 1.0 / n_pts, 2.0 / n_pts))
  norm_s <- ifelse(k_vec == 0L, 0.0, sqrt(2.0 / n_pts))

  list(
    Cx = norm_c * cos_val,
    Sx = norm_s * sin_val
  )
}

#' Build orthonormal 1D real Fourier transform matrix for periodic x on cell centers
#'
#' Grid points are `x_i = (i - 0.5) * dx` (`i = 1..I`).
#' Modes are ordered `[c_0, c_1, s_1, ..., c_{Nx}, s_{Nx}]` of total length `M = 2*Nx + 1`.
build_real_fourier_1d_num <- function(n_max, n_pts) {
  M <- 2L * n_max + 1L
  Fx <- matrix(0.0, nrow = M, ncol = n_pts)
  Fx[1L, ] <- sqrt(1.0 / n_pts)

  if (n_max >= 1L) {
    two_i_p1 <- 2L * (0:(n_pts - 1L)) + 1L
    scale <- sqrt(2.0 / n_pts)
    for (m in seq_len(n_max)) {
      # Exact angle theta_{m,i} = 2*pi*m*(2*i+1)/(2*I) = (m*(2*i+1) mod (2*I)) * pi / I
      # Reduce to integer index mod (4*I) for quarter-turn folding
      r_mod <- (2L * m * two_i_p1) %% (4L * n_pts)
      # Cosine
      r_c <- pmin(r_mod, 4L * n_pts - r_mod)
      sign_c <- ifelse(r_c < n_pts, 1.0, ifelse(r_c > n_pts, -1.0, 0.0))
      r_c_q1 <- pmin(r_c, 2L * n_pts - r_c)
      cos_val <- sign_c * cos((r_c_q1 * pi) / (2.0 * n_pts))
      # Sine
      sign_s <- ifelse(
        (r_mod == 0L) | (r_mod == 2L * n_pts),
        0.0,
        ifelse(r_mod < 2L * n_pts, 1.0, -1.0)
      )
      r_s <- r_mod %% (2L * n_pts)
      r_s_q1 <- pmin(r_s, 2L * n_pts - r_s)
      sin_val <- sign_s * sin((r_s_q1 * pi) / (2.0 * n_pts))

      Fx[2L * m, ] <- scale * cos_val
      Fx[2L * m + 1L, ] <- scale * sin_val
    }
  }
  Fx
}

#' Build lateral boundary cosine-tapered sponge weights mu_lat(x) in [0, 1]
build_sponge_weight <- function(I, sponge_width = 0L) {
  wx <- numeric(I)
  sw <- as.integer(sponge_width)
  if (sw > 0L) {
    for (i in seq_len(I)) {
      dist_edge <- min(i - 1L, I - i)
      if (dist_edge < sw) {
        s <- (sw - dist_edge) / sw
        wx[i] <- 0.5 * (1.0 - cos(pi * s))
      }
    }
  }
  wx
}

#' Initialize a 2D horizontal grid and spectral operators
#'
#' @param I Number of horizontal grid points (`I >= 4`).
#' @param dx Horizontal grid spacing [m].
#' @param bc Lateral boundary condition: `"specified"` (DCT-II/DST-II perturbation
#'   formulation matching `jafes.regional`) or `"cyclic"` (periodic real Fourier).
#' @param Nx Optional maximum horizontal wavenumber index:
#'   - For `"specified"`: `0 <= Nx <= I - 1` (default `floor(2 * I / 3)` for dealiasing).
#'   - For `"cyclic"`: `0 <= Nx <= floor((I - 1) / 2)` (default `floor(I / 3)` for 3/2 dealiasing).
#' @param sponge_width Number of grid cells in each lateral relaxation zone
#'   (used only when `bc = "specified"`).
#' @return A named list (`nh2d_grid`) with precomputed float64 `torch_tensor`s.
init_horizontal_grid <- function(
  I,
  dx = 100.0,
  bc = c("specified", "cyclic"),
  Nx = NULL,
  sponge_width = 0L
) {
  bc <- match.arg(bc)
  I <- as.integer(I)
  if (I < 4L) {
    stop("I must be >= 4, got ", I)
  }
  dx_val <- as.numeric(dx)
  Lx <- I * dx_val
  x_num <- (seq_len(I) - 0.5) * dx_val

  if (bc == "specified") {
    Nx_val <- if (is.null(Nx)) as.integer(floor((2.0 * I) / 3.0)) else as.integer(Nx)
    if (Nx_val < 1L || Nx_val > I - 1L) {
      stop("For bc='specified', Nx must be in [1, ", I - 1L, "], got ", Nx_val)
    }
    M <- Nx_val + 1L
    mats <- build_dct_dst_1d_num(Nx_val, I)
    Cx_num <- mats$Cx
    Sx_num <- mats$Sx

    m_idx <- 0:Nx_val
    kh_num <- m_idx * pi / Lx
    n_eff_num <- as.numeric(m_idx)
    lap_num <- -(kh_num^2)
    inv_lap_num <- ifelse(lap_num < 0.0, 1.0 / lap_num, 0.0)
    unique_mode_idx <- seq_len(M)
    kh_unique_num <- kh_num

    # Derivative & velocity conversion matrices are diagonal in specified mode
    Fx_num <- Cx_num
    D_spec_mat_num <- NULL
    U_from_D_mat_num <- NULL
    D_from_U_mat_num <- NULL
  } else {
    max_nx <- as.integer(floor((I - 1L) / 2.0))
    Nx_val <- if (is.null(Nx)) as.integer(min(max_nx, max(1L, floor(I / 3.0)))) else as.integer(Nx)
    if (Nx_val < 1L || Nx_val > max_nx) {
      stop("For bc='cyclic', Nx must be in [1, ", max_nx, "], got ", Nx_val)
    }
    M <- 2L * Nx_val + 1L
    Fx_num <- build_real_fourier_1d_num(Nx_val, I)
    Cx_num <- Fx_num
    Sx_num <- Fx_num

    m_unique <- 0:Nx_val
    kh_unique_num <- 2.0 * pi * m_unique / Lx
    # Expand to mode vector [0, 1, 1, 2, 2, ..., Nx, Nx]
    kh_num <- numeric(M)
    n_eff_num <- numeric(M)
    unique_mode_idx <- integer(M)
    kh_num[1L] <- 0.0
    n_eff_num[1L] <- 0.0
    unique_mode_idx[1L] <- 1L

    # Sparse block-diagonal spectral derivative operators in real Fourier basis:
    # d/dx(c_m) = -k_m s_m,  d/dx(s_m) = +k_m c_m
    # So for f_hat = [..., a_m, b_m, ...]:
    #   (df/dx)_hat[c_m] = +k_m * b_m
    #   (df/dx)_hat[s_m] = -k_m * a_m
    # And u = D_x^{-1} D (for m >= 1):
    #   u_hat[c_m] = -D_hat[s_m] / k_m
    #   u_hat[s_m] = +D_hat[c_m] / k_m
    D_spec_mat_num <- matrix(0.0, nrow = M, ncol = M)
    U_from_D_mat_num <- matrix(0.0, nrow = M, ncol = M)
    for (m in seq_len(Nx_val)) {
      km <- kh_unique_num[m + 1L]
      ic <- 2L * m
      is <- 2L * m + 1L
      kh_num[ic] <- km
      kh_num[is] <- km
      n_eff_num[ic] <- as.numeric(m)
      n_eff_num[is] <- as.numeric(m)
      unique_mode_idx[ic] <- m + 1L
      unique_mode_idx[is] <- m + 1L

      # Output row = ic (cos): +km * input[is] (sin)
      # Output row = is (sin): -km * input[ic] (cos)
      D_spec_mat_num[ic, is] <- km
      D_spec_mat_num[is, ic] <- -km

      # Inverse: u_hat[ic] = -D_hat[is]/km, u_hat[is] = +D_hat[ic]/km
      U_from_D_mat_num[ic, is] <- -1.0 / km
      U_from_D_mat_num[is, ic] <- 1.0 / km
    }
    D_from_U_mat_num <- D_spec_mat_num
    lap_num <- -(kh_num^2)
    inv_lap_num <- ifelse(lap_num < 0.0, 1.0 / lap_num, 0.0)
  }

  sponge_num <- if (bc == "specified") build_sponge_weight(I, sponge_width) else numeric(I)

  # Mask for zeroing mode 1 (m = 0) of divergence (always 0 in both BCs)
  div_zero_mask_num <- rep(1.0, M)
  div_zero_mask_num[1L] <- 0.0

  structure(
    list(
      I = I,
      Nx = Nx_val,
      M = M,
      n_unique = Nx_val + 1L,
      bc = bc,
      dx = dx_val,
      Lx = Lx,
      x_num = x_num,
      x = as_f64_tensor(x_num),
      kh_num = kh_num,
      kh = as_f64_tensor(kh_num),
      kh_unique_num = kh_unique_num,
      kh_unique = as_f64_tensor(kh_unique_num),
      unique_mode_idx = unique_mode_idx,
      n_eff_num = n_eff_num,
      n_eff = as_f64_tensor(n_eff_num),
      lap_num = lap_num,
      lap = as_f64_tensor(lap_num),
      inv_lap = as_f64_tensor(inv_lap_num),
      div_mask = as_f64_tensor(div_zero_mask_num),
      Cx = as_f64_tensor(Cx_num),
      Cx_T = as_f64_tensor(t(Cx_num)),
      Sx = as_f64_tensor(Sx_num),
      Sx_T = as_f64_tensor(t(Sx_num)),
      D_spec_mat = if (is.null(D_spec_mat_num)) NULL else as_f64_tensor(D_spec_mat_num),
      D_spec_mat_T = if (is.null(D_spec_mat_num)) NULL else as_f64_tensor(t(D_spec_mat_num)),
      U_from_D_mat_T = if (is.null(U_from_D_mat_num)) NULL else as_f64_tensor(t(U_from_D_mat_num)),
      sponge_weight_num = sponge_num,
      sponge_weight = as_f64_tensor(sponge_num)
    ),
    class = "nh2d_grid"
  )
}

#' Transform a grid-space field `(..., I)` to spectral space `(..., M)`
#'
#' @param field_grid `torch_tensor` of shape `(K, I)` or `(I,)`.
#' @param grid Precomputed `nh2d_grid`.
#' @param basis `"c"` (cosine / full real Fourier) or `"s"` (sine for `bc = "specified"`).
#' @return Spectral coefficient `torch_tensor` of shape `(K, M)` or `(M,)`.
grid_to_spec <- function(field_grid, grid, basis = "c") {
  is_1d <- (field_grid$ndim == 1L)
  f_2d <- if (is_1d) field_grid$unsqueeze(1) else field_grid
  if (grid$bc == "specified" && basis == "s") {
    out <- torch::torch_matmul(f_2d, grid$Sx_T)
    out <- out * grid$div_mask$unsqueeze(1)
  } else {
    out <- torch::torch_matmul(f_2d, grid$Cx_T)
  }
  if (is_1d) out$squeeze(1) else out
}

#' Synthesize a spectral field `(..., M)` to grid space `(..., I)`
#'
#' @param field_spec `torch_tensor` of shape `(K, M)` or `(M,)`.
#' @param grid Precomputed `nh2d_grid`.
#' @param basis `"c"` (cosine / full real Fourier) or `"s"` (sine for `bc = "specified"`).
#' @return Grid-space `torch_tensor` of shape `(K, I)` or `(I,)`.
spec_to_grid <- function(field_spec, grid, basis = "c") {
  is_1d <- (field_spec$ndim == 1L)
  s_2d <- if (is_1d) field_spec$unsqueeze(1) else field_spec
  if (grid$bc == "specified" && basis == "s") {
    s_clean <- s_2d * grid$div_mask$unsqueeze(1)
    out <- torch::torch_matmul(s_clean, grid$Sx)
  } else {
    out <- torch::torch_matmul(s_2d, grid$Cx)
  }
  if (is_1d) out$squeeze(1) else out
}

#' Compute exact horizontal derivative df/dx in grid space from spectral scalar field
#'
#' - For `bc = "specified"`: d/dx cos(k_m x) = -k_m sin(k_m x) -> synthesize in `"s"`.
#' - For `bc = "cyclic"`: apply block-diagonal derivative matrix in real Fourier space
#'   then synthesize.
spec_dx_to_grid <- function(scalar_spec, grid) {
  is_1d <- (scalar_spec$ndim == 1L)
  s_2d <- if (is_1d) scalar_spec$unsqueeze(1) else scalar_spec
  if (grid$bc == "specified") {
    df_dx_spec <- -s_2d * grid$kh$unsqueeze(1)
    out <- torch::torch_matmul(df_dx_spec, grid$Sx)
  } else {
    # (K, M) %*% t(D_spec_mat) -> (K, M)
    df_dx_spec <- torch::torch_matmul(s_2d, grid$D_spec_mat_T)
    out <- torch::torch_matmul(df_dx_spec, grid$Cx)
  }
  if (is_1d) out$squeeze(1) else out
}

#' Transform grid-space zonal wind (or tendency) u to spectral divergence D = du/dx and u_mean
#'
#' @param u_grid `torch_tensor` of shape `(K, I)`.
#' @param grid Precomputed `nh2d_grid`.
#' @return Named list `(delta_spec, u_mean)`.
u_to_div_spec <- function(u_grid, grid) {
  if (grid$bc == "specified") {
    u_spec <- grid_to_spec(u_grid, grid, basis = "s")
    delta_spec <- (u_spec * grid$kh$unsqueeze(1)) * grid$div_mask$unsqueeze(1)
    u_mean <- torch::torch_zeros(u_grid$shape[1], dtype = torch::torch_float64())
  } else {
    u_spec <- grid_to_spec(u_grid, grid, basis = "c")
    delta_spec <- torch::torch_matmul(u_spec, grid$D_spec_mat_T) * grid$div_mask$unsqueeze(1)
    u_mean <- u_grid$mean(dim = 2)
  }
  list(delta_spec = delta_spec, u_mean = u_mean)
}

#' Invert spectral divergence delta_spec (and u_mean for cyclic BC) to grid zonal wind u
#'
#' @param delta_spec `torch_tensor` of shape `(K, M)`.
#' @param grid Precomputed `nh2d_grid`.
#' @param u_mean Optional `torch_tensor` of shape `(K,)` (used when `bc = "cyclic"`).
#' @return Grid-space zonal wind `torch_tensor` of shape `(K, I)`.
div_spec_to_u <- function(delta_spec, grid, u_mean = NULL) {
  d_clean <- delta_spec * grid$div_mask$unsqueeze(1)
  if (grid$bc == "specified") {
    # u_hat[m] = D_hat[m] / k_m for m >= 1, 0 for m = 0
    inv_k <- -grid$kh * grid$inv_lap # = 1/k_m for k_m > 0, 0 for k_m = 0
    u_spec <- d_clean * inv_k$unsqueeze(1)
    return(spec_to_grid(u_spec, grid, basis = "s"))
  } else {
    u_osc_spec <- torch::torch_matmul(d_clean, grid$U_from_D_mat_T)
    u_osc <- spec_to_grid(u_osc_spec, grid, basis = "c")
    if (!is.null(u_mean)) {
      return(u_osc + u_mean$unsqueeze(2))
    }
    return(u_osc)
  }
}

#' Build low-pass hydrostatic mask chi in [0, 1] with optional m=0 base weight wtg
chi_mask_1d <- function(
  grid,
  N_H = NULL,
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M
) {
  if (is.null(N_H)) {
    kh_cut <- pi / as.numeric(hydrostatic_scale_m)
    chi_num <- as.numeric(grid$kh_num <= kh_cut + 1e-12)
  } else {
    chi_num <- as.numeric(grid$n_eff_num <= as.numeric(N_H))
  }
  if (wtg != 0.0) {
    chi_num[1L] <- chi_num[1L] * (1.0 - as.numeric(wtg))
  }
  as_f64_tensor(chi_num)
}

#' Decompose temperature perturbation T* = T_bar* + T'* at hydrostatic cutoff N_H
#'
#' @param T_field Spectral `(K, M)` or grid `(K, I)` tensor.
#' @param grid Precomputed `nh2d_grid`.
#' @param N_H Hydrostatic wavenumber cutoff (`-1` for T_bar = T_b, `0` for domain mean,
#'   `NULL` for automatic 10 km physical scale cutoff).
#' @param space `"spec"` or `"grid"`.
#' @param wtg Base-state weight in `[0, 1]` on the horizontal domain-mean mode (m = 0).
#' @param hydrostatic_scale_m Physical half-wavelength [m] when `N_H` is `NULL`.
#' @return Named list `(T_bar, T_prime)` in the requested space.
filter_hydrostatic_temperature <- function(
  T_field,
  grid,
  N_H = NULL,
  space = c("spec", "grid"),
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M
) {
  space <- match.arg(space)
  chi <- chi_mask_1d(grid, N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m)
  if (space == "spec") {
    T_bar <- T_field * chi$unsqueeze(1)
    T_prime <- T_field - T_bar
    return(list(T_bar = T_bar, T_prime = T_prime))
  }
  T_spec <- grid_to_spec(T_field, grid, basis = "c")
  T_bar_spec <- T_spec * chi$unsqueeze(1)
  T_bar_grid <- spec_to_grid(T_bar_spec, grid, basis = "c")
  T_prime_grid <- T_field - T_bar_grid
  list(T_bar = T_bar_grid, T_prime = T_prime_grid)
}

#' Compute spectral hyper-diffusion damping rates gamma_diff(m) [s^-1]
#'
#' Evaluates `(1 / tau_diff_sec) * (k_h / k_{h,max})^nd_diff` for even `nd_diff >= 2`.
compute_hyperdiffusion_rates <- function(
  grid,
  nd_diff = 4L,
  tau_diff_sec = 120.0
) {
  nd <- as.integer(nd_diff)
  if (nd < 2L || (nd %% 2L != 0L)) {
    stop("nd_diff must be an even integer >= 2, got ", nd)
  }
  if (is.null(tau_diff_sec) || tau_diff_sec <= 0.0) {
    return(torch::torch_zeros(grid$M, dtype = torch::torch_float64()))
  }
  kh_max <- max(grid$kh_num, 1e-12)
  eta <- grid$kh_num / kh_max
  gamma_num <- (1.0 / as.numeric(tau_diff_sec)) * (eta^nd)
  as_f64_tensor(gamma_num)
}

#' Compute second-order finite-difference horizontal gradient df/dx for base fields
#'
#' Uses periodic wrap-around when `grid$bc == "cyclic"` and one-sided boundary
#' differences when `grid$bc == "specified"`.
centered_grid_dx <- function(field, grid) {
  is_1d <- (field$ndim == 1L)
  f_2d <- if (is_1d) field$unsqueeze(1) else field
  I <- grid$I
  dx <- grid$dx

  if (grid$bc == "cyclic") {
    f_right <- torch::torch_cat(list(f_2d[, 2:I, drop = FALSE], f_2d[, 1:1, drop = FALSE]), dim = 2)
    f_left <- torch::torch_cat(list(f_2d[, I:I, drop = FALSE], f_2d[, 1:(I - 1L), drop = FALSE]), dim = 2)
    out <- (f_right - f_left) / (2.0 * dx)
  } else {
    df_int <- (f_2d[, 3:I, drop = FALSE] - f_2d[, 1:(I - 2L), drop = FALSE]) / (2.0 * dx)
    df_left <- (f_2d[, 2:2, drop = FALSE] - f_2d[, 1:1, drop = FALSE]) / dx
    df_right <- (f_2d[, I:I, drop = FALSE] - f_2d[, (I - 1L):(I - 1L), drop = FALSE]) / dx
    out <- torch::torch_cat(list(df_left, df_int, df_right), dim = 2)
  }
  if (is_1d) out$squeeze(1) else out
}
