# 2D horizontal (x) spectral grid and transforms for nh2d
# Supports two lateral boundary conditions:
#   - bc = "specified": Orthonormal DCT-II / DST-II perturbation basis
#   - bc = "cyclic"   : Periodic orthonormal real Fourier basis

# Internal: first-quadrant folded cos/sin for integer angle index mod (4 * n_pts)
folded_cos_sin <- function(m_mod, n_pts) {
  m_c <- pmin(m_mod, 4L * n_pts - m_mod)
  sign_c <- ifelse(m_c < n_pts, 1, ifelse(m_c > n_pts, -1, 0))
  cos_val <- sign_c * cos((pmin(m_c, 2L * n_pts - m_c) * pi) / (2 * n_pts))

  sign_s <- ifelse(
    (m_mod == 0L) | (m_mod == 2L * n_pts), 0,
    ifelse(m_mod < 2L * n_pts, 1, -1)
  )
  m_s <- m_mod %% (2L * n_pts)
  sin_val <- sign_s * sin((pmin(m_s, 2L * n_pts - m_s) * pi) / (2 * n_pts))

  list(cos = cos_val, sin = sin_val)
}

# Internal: orthonormal 1D DCT-II (Cx) and DST-II (Sx) matrices
build_dct_dst_1d_num <- function(n_max, n_pts) {
  k_vec <- 0:n_max
  two_i_p1 <- 2L * seq.int(0L, n_pts - 1L) + 1L
  m_mod <- outer(k_vec, two_i_p1, "*") %% (4L * n_pts)
  cs <- folded_cos_sin(m_mod, n_pts)

  norm_c <- sqrt(ifelse(k_vec == 0L, 1 / n_pts, 2 / n_pts))
  norm_s <- ifelse(k_vec == 0L, 0, sqrt(2 / n_pts))
  list(Cx = norm_c * cs$cos, Sx = norm_s * cs$sin)
}

# Internal: orthonormal 1D real Fourier matrix ordered [c_0, c_1..c_{Nx}, s_1..s_{Nx}]
build_real_fourier_1d_num <- function(n_max, n_pts) {
  two_i_p1 <- 2L * seq.int(0L, n_pts - 1L) + 1L
  c0 <- matrix(sqrt(1 / n_pts), nrow = 1L, ncol = n_pts)
  if (n_max < 1L) return(c0)

  m_pos <- seq_len(n_max)
  r_mod <- outer(2L * m_pos, two_i_p1, "*") %% (4L * n_pts)
  cs <- folded_cos_sin(r_mod, n_pts)
  scale <- sqrt(2 / n_pts)
  rbind(c0, scale * cs$cos, scale * cs$sin)
}

# Internal: O(KM) spectral derivative in cyclic real Fourier space
cyclic_spec_dx <- function(s_2d, grid) {
  Nx <- grid$Nx
  M <- grid$M
  z_col <- f64_zeros(s_2d$shape[1], 1L)
  f_cos <- s_2d[, 2:(Nx + 1L), drop = FALSE]
  f_sin <- s_2d[, (Nx + 2L):M, drop = FALSE]
  torch_cat(list(z_col, f_sin * grid$k_pos_row, -f_cos * grid$k_pos_row), dim = 2L)
}

# Internal: low-pass hydrostatic mask chi in [0, 1]
chi_mask_1d <- function(
  grid,
  N_H = NULL,
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M
) {
  chi_num <- if (is.null(N_H)) {
    as.numeric(grid$kh_num <= (pi / as.numeric(hydrostatic_scale_m)) + 1e-12)
  } else {
    as.numeric(grid$n_eff_num <= as.numeric(N_H))
  }
  if (wtg != 0) chi_num[1L] <- chi_num[1L] * (1 - as.numeric(wtg))
  as_f64_tensor(chi_num)
}

#' Build Lateral Boundary Cosine-Tapered Sponge Weights
#'
#' @param I Integer number of horizontal grid points.
#' @param sponge_width Number of grid cells in each lateral relaxation zone.
#' @return Numeric vector of length `I` with values in `[0, 1]`.
#' @export
build_sponge_weight <- function(I, sponge_width = 0L) {
  sw <- as.integer(sponge_width)
  if (sw <= 0L) return(numeric(I))
  dist_edge <- pmin(seq_len(I) - 1L, I - seq_len(I))
  s <- pmax(0, (sw - dist_edge) / sw)
  ifelse(dist_edge < sw, 0.5 * (1 - cos(pi * s)), 0)
}

#' Initialize a 2D Horizontal Spectral Grid
#'
#' Constructs a cell-centered horizontal grid and orthonormal spectral transform
#' operators supporting either `"specified"` (DCT-II/DST-II perturbation) or
#' `"cyclic"` (periodic real Fourier) lateral boundary conditions.
#'
#' @param I Number of horizontal grid points (`I >= 4`).
#' @param dx Horizontal grid spacing in metres.
#' @param bc Lateral boundary condition: `"specified"` or `"cyclic"`.
#' @param Nx Optional maximum horizontal wavenumber index. Defaults to
#'   `floor(2 * I / 3)` for `"specified"` and `floor(I / 3)` for `"cyclic"`.
#' @param sponge_width Number of grid cells in each lateral relaxation zone
#'   (used only when `bc = "specified"`).
#' @return An `nh2d_grid` object containing precomputed float64 tensors and metadata.
#' @export
init_horizontal_grid <- function(
  I,
  dx = 100.0,
  bc = c("specified", "cyclic"),
  Nx = NULL,
  sponge_width = 0L
) {
  bc <- match.arg(bc)
  I <- as.integer(I)
  if (I < 4L) stop("I must be >= 4, got ", I)
  dx_val <- as.numeric(dx)
  Lx <- I * dx_val
  x_num <- (seq_len(I) - 0.5) * dx_val

  if (bc == "specified") {
    Nx_val <- if (is.null(Nx)) as.integer(floor(2 * I / 3)) else as.integer(Nx)
    if (Nx_val < 1L || Nx_val > I - 1L) {
      stop("For bc = 'specified', Nx must be in [1, ", I - 1L, "], got ", Nx_val)
    }
    M <- Nx_val + 1L
    mats <- build_dct_dst_1d_num(Nx_val, I)
    Cx_num <- mats$Cx
    Sx_num <- mats$Sx

    m_idx <- 0:Nx_val
    kh_unique_num <- m_idx * pi / Lx
    kh_num <- kh_unique_num
    n_eff_num <- as.numeric(m_idx)
    unique_mode_idx <- seq_len(M)
    k_pos_num <- NULL
  } else {
    max_nx <- as.integer(floor((I - 1L) / 2))
    Nx_val <- if (is.null(Nx)) as.integer(min(max_nx, max(1L, floor(I / 3)))) else as.integer(Nx)
    if (Nx_val < 1L || Nx_val > max_nx) {
      stop("For bc = 'cyclic', Nx must be in [1, ", max_nx, "], got ", Nx_val)
    }
    M <- 2L * Nx_val + 1L
    Cx_num <- build_real_fourier_1d_num(Nx_val, I)
    Sx_num <- Cx_num

    m_unique <- 0:Nx_val
    kh_unique_num <- 2 * pi * m_unique / Lx
    m_pos <- seq_len(Nx_val)
    k_pos_num <- kh_unique_num[-1L]

    kh_num <- c(0, k_pos_num, k_pos_num)
    n_eff_num <- c(0, as.numeric(m_pos), as.numeric(m_pos))
    unique_mode_idx <- c(1L, m_pos + 1L, m_pos + 1L)
  }

  lap_num <- -(kh_num^2)
  inv_lap_num <- ifelse(lap_num < 0, 1 / lap_num, 0)
  inv_k_num <- ifelse(kh_num > 0, 1 / kh_num, 0)
  sponge_num <- if (bc == "specified") build_sponge_weight(I, sponge_width) else numeric(I)
  div_mask_num <- c(0, rep(1, M - 1L))

  kh_t <- as_f64_tensor(kh_num)
  lap_t <- as_f64_tensor(lap_num)
  div_mask_t <- as_f64_tensor(div_mask_num)
  inv_k_t <- as_f64_tensor(inv_k_num)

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
      kh = kh_t,
      kh_unique_num = kh_unique_num,
      kh_unique = as_f64_tensor(kh_unique_num),
      unique_mode_idx = unique_mode_idx,
      n_eff_num = n_eff_num,
      n_eff = as_f64_tensor(n_eff_num),
      lap_num = lap_num,
      lap = lap_t,
      inv_lap = as_f64_tensor(inv_lap_num),
      div_mask = div_mask_t,
      kh_row = kh_t$unsqueeze(1L),
      mu_row = (-lap_t)$unsqueeze(1L),
      inv_k_row = inv_k_t$unsqueeze(1L),
      div_mask_row = div_mask_t$unsqueeze(1L),
      k_pos_row = if (is.null(k_pos_num)) NULL else as_f64_tensor(k_pos_num)$unsqueeze(1L),
      inv_k_pos_row = if (is.null(k_pos_num)) NULL else as_f64_tensor(1 / k_pos_num)$unsqueeze(1L),
      zeros_row = f64_zeros(1L, I),
      Cx = as_f64_tensor(Cx_num),
      Cx_T = as_f64_tensor(t(Cx_num)),
      Sx = as_f64_tensor(Sx_num),
      Sx_T = as_f64_tensor(t(Sx_num)),
      sponge_weight_num = sponge_num,
      sponge_weight = as_f64_tensor(sponge_num)
    ),
    class = "nh2d_grid"
  )
}

#' @export
print.nh2d_grid <- function(x, ...) {
  cat(sprintf(
    "<nh2d_grid> bc = '%s' | I = %d (dx = %.1f m, Lx = %.1f m) | Nx = %d (M = %d modes)\n",
    x$bc, x$I, x$dx, x$Lx, x$Nx, x$M
  ))
  invisible(x)
}

#' Horizontal Spectral Transforms, Derivatives, Filtering, and Diffusion
#'
#' Orthonormal spectral transforms, exact horizontal derivatives, velocity-divergence
#' conversions, hydrostatic temperature low-pass filtering, hyperdiffusion rates,
#' and finite-difference gradients for base fields.
#'
#' @param field_grid Grid-space `torch_tensor` `(K, I)` or `(I,)`.
#' @param field_spec Spectral `torch_tensor` `(K, M)` or `(M,)`.
#' @param scalar_spec Spectral scalar `torch_tensor` `(K, M)` or `(M,)`.
#' @param u_grid Grid-space horizontal wind `torch_tensor` `(K, I)`.
#' @param delta_spec Spectral horizontal divergence `torch_tensor` `(K, M)`.
#' @param u_mean Optional `(K,)` domain-mean horizontal wind (used when `bc = "cyclic"`).
#' @param T_field Temperature perturbation in spectral or grid space.
#' @param field Grid-space base field `(K, I)` or `(I,)`.
#' @param grid Precomputed `nh2d_grid` from [init_horizontal_grid()].
#' @param basis Spectral basis: `"c"` (cosine / real Fourier) or `"s"` (sine, `specified` BC).
#' @param N_H Hydrostatic wavenumber cutoff (`-1`, `0`, positive integer, or `NULL` for
#'   physical scale `hydrostatic_scale_m`).
#' @param space `"spec"` or `"grid"`.
#' @param wtg Base-state weight in `[0, 1]` on horizontal domain-mean mode.
#' @param hydrostatic_scale_m Physical half-wavelength cutoff in metres when `N_H` is `NULL`.
#' @param nd_diff Even integer hyperdiffusion order (`>= 2`).
#' @param tau_diff_sec Hyperdiffusion e-folding timescale in seconds at maximum wavenumber.
#' @return A `torch_tensor` or named list of tensors.
#' @name horizontal_transforms
#' @export
grid_to_spec <- function(field_grid, grid, basis = "c") {
  is_1d <- (field_grid$ndim == 1L)
  f_2d <- if (is_1d) field_grid$unsqueeze(1L) else field_grid
  if (grid$bc == "specified" && basis == "s") {
    out <- (f_2d %*% grid$Sx_T) * grid$div_mask_row
  } else {
    out <- f_2d %*% grid$Cx_T
  }
  if (is_1d) out$squeeze(1L) else out
}

#' @rdname horizontal_transforms
#' @export
spec_to_grid <- function(field_spec, grid, basis = "c") {
  is_1d <- (field_spec$ndim == 1L)
  s_2d <- if (is_1d) field_spec$unsqueeze(1L) else field_spec
  if (grid$bc == "specified" && basis == "s") {
    out <- (s_2d * grid$div_mask_row) %*% grid$Sx
  } else {
    out <- s_2d %*% grid$Cx
  }
  if (is_1d) out$squeeze(1L) else out
}

#' @rdname horizontal_transforms
#' @export
spec_dx_to_grid <- function(scalar_spec, grid) {
  is_1d <- (scalar_spec$ndim == 1L)
  s_2d <- if (is_1d) scalar_spec$unsqueeze(1L) else scalar_spec
  if (grid$bc == "specified") {
    out <- (-s_2d * grid$kh_row) %*% grid$Sx
  } else {
    out <- cyclic_spec_dx(s_2d, grid) %*% grid$Cx
  }
  if (is_1d) out$squeeze(1L) else out
}

#' @rdname horizontal_transforms
#' @export
u_to_div_spec <- function(u_grid, grid) {
  if (grid$bc == "specified") {
    u_spec <- grid_to_spec(u_grid, grid, basis = "s")
    delta_spec <- (u_spec * grid$kh_row) * grid$div_mask_row
    u_mean <- f64_zeros(u_grid$shape[1])
  } else {
    u_spec <- grid_to_spec(u_grid, grid, basis = "c")
    delta_spec <- cyclic_spec_dx(u_spec, grid)
    u_mean <- u_grid$mean(dim = 2L)
  }
  list(delta_spec = delta_spec, u_mean = u_mean)
}

#' @rdname horizontal_transforms
#' @export
div_spec_to_u <- function(delta_spec, grid, u_mean = NULL) {
  d_clean <- delta_spec * grid$div_mask_row
  if (grid$bc == "specified") {
    return(spec_to_grid(d_clean * grid$inv_k_row, grid, basis = "s"))
  }

  Nx <- grid$Nx
  M <- grid$M
  z_col <- f64_zeros(d_clean$shape[1], 1L)
  d_cos <- d_clean[, 2:(Nx + 1L), drop = FALSE]
  d_sin <- d_clean[, (Nx + 2L):M, drop = FALSE]
  u_osc_spec <- torch_cat(
    list(z_col, -d_sin * grid$inv_k_pos_row, d_cos * grid$inv_k_pos_row),
    dim = 2L
  )
  u_osc <- spec_to_grid(u_osc_spec, grid, basis = "c")
  if (!is.null(u_mean)) u_osc + u_mean$unsqueeze(2L) else u_osc
}

#' @rdname horizontal_transforms
#' @export
filter_hydrostatic_temperature <- function(
  T_field,
  grid,
  N_H = NULL,
  space = c("spec", "grid"),
  wtg = 0.0,
  hydrostatic_scale_m = DEFAULT_HYDROSTATIC_SCALE_M
) {
  space <- match.arg(space)
  chi_row <- chi_mask_1d(grid, N_H = N_H, wtg = wtg, hydrostatic_scale_m = hydrostatic_scale_m)$unsqueeze(1L)
  if (space == "spec") {
    T_bar <- T_field * chi_row
    return(list(T_bar = T_bar, T_prime = T_field - T_bar))
  }
  T_bar_spec <- grid_to_spec(T_field, grid, basis = "c") * chi_row
  T_bar_grid <- spec_to_grid(T_bar_spec, grid, basis = "c")
  list(T_bar = T_bar_grid, T_prime = T_field - T_bar_grid)
}

#' @rdname horizontal_transforms
#' @export
compute_hyperdiffusion_rates <- function(grid, nd_diff = 4L, tau_diff_sec = 120.0) {
  nd <- as.integer(nd_diff)
  if (nd < 2L || (nd %% 2L != 0L)) {
    stop("nd_diff must be an even integer >= 2, got ", nd)
  }
  if (is.null(tau_diff_sec) || tau_diff_sec <= 0) {
    return(f64_zeros(grid$M))
  }
  eta <- grid$kh_num / max(grid$kh_num, 1e-12)
  as_f64_tensor((eta^nd) / as.numeric(tau_diff_sec))
}

#' @rdname horizontal_transforms
#' @export
centered_grid_dx <- function(field, grid) {
  is_1d <- (field$ndim == 1L)
  f_2d <- if (is_1d) field$unsqueeze(1L) else field
  I <- grid$I
  dx <- grid$dx

  if (grid$bc == "cyclic") {
    f_right <- torch_cat(list(f_2d[, 2:I, drop = FALSE], f_2d[, 1:1, drop = FALSE]), dim = 2L)
    f_left <- torch_cat(list(f_2d[, I:I, drop = FALSE], f_2d[, 1:(I - 1L), drop = FALSE]), dim = 2L)
    out <- (f_right - f_left) / (2 * dx)
  } else {
    df_int <- (f_2d[, 3:I, drop = FALSE] - f_2d[, 1:(I - 2L), drop = FALSE]) / (2 * dx)
    df_left <- (f_2d[, 2:2, drop = FALSE] - f_2d[, 1:1, drop = FALSE]) / dx
    df_right <- (f_2d[, I:I, drop = FALSE] - f_2d[, (I - 1L):(I - 1L), drop = FALSE]) / dx
    out <- torch_cat(list(df_left, df_int, df_right), dim = 2L)
  }
  if (is_1d) out$squeeze(1L) else out
}
