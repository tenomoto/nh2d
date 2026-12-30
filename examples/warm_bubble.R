#!/usr/bin/env Rscript
# 2D Non-Hydrostatic Rising Warm Bubble Benchmark (Robert 1993; Juang 2000; Enomoto & Juang 2012)
# Compares:
#   1) RSM Default: T_bar = T_b (N_H = -1, specified BC)
#   2) Simulated 10 km Domain Avg: TDAV (N_H = 0, wtg = 0.872, specified BC)
#   3) Cyclic BC: T_bar = T_b (N_H = -1, cyclic BC)
# Visualization uses strictly base R graphics and hcl.colors() perceptual palettes.

if (requireNamespace("nh2d", quietly = TRUE)) {
  library(nh2d)
} else if (requireNamespace("pkgload", quietly = TRUE)) {
  pkgload::load_all(if (file.exists("DESCRIPTION")) "." else "..", quiet = TRUE)
} else {
  stop("Install nh2d (R CMD INSTALL .) or install pkgload.")
}

#' Construct the 180-layer stretched sigma_half profile of Juang (2000)
build_juang2000_sigma_half <- function() {
  n_upper <- 20L
  j_idx <- seq(0, n_upper - 1L) / (n_upper - 1L)
  p_lo <- 0.1
  p_hi <- 2.0
  for (iter in seq_len(80L)) {
    p_mid <- 0.5 * (p_lo + p_hi)
    s_sum <- sum(0.002 + 0.062 * (j_idx^p_mid))
    if (s_sum > 0.840) {
      p_lo <- p_mid
    } else {
      p_hi <- p_mid
    }
  }
  p_opt <- 0.5 * (p_lo + p_hi)
  ds_upper_from_084 <- 0.002 + 0.062 * (j_idx^p_opt)
  ds_upper_top_to_084 <- rev(ds_upper_from_084)
  ds_lower <- rep(0.001, 160L)
  ds_all <- c(ds_upper_top_to_084, ds_lower)
  sh <- c(0.0, cumsum(ds_all))
  sh[21L] <- 0.840
  sh[length(sh)] <- 1.0
  sh
}

run_warm_case <- function(
  state_0, base, grid, vgrid, T_ref,
  dt, t_end, save_interval,
  N_H, wtg, diffac, p_surf_ref, label
) {
  n_total <- as.integer(round(t_end / dt))
  n_per_save <- as.integer(round(save_interval / dt))
  enable_diss <- (diffac > 0.0)
  tau_diff_sec <- if (enable_diss) diffac * dt else 25.0

  si_euler <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = dt,
    N_H = N_H, T_ref = T_ref, wtg = wtg,
    is_forward_step = TRUE, ra_coeff = 0.08,
    nd_diff = 6L, enable_dissipation = enable_diss,
    tau_diff_sec = tau_diff_sec, scalar_diff_ratio = 0.5,
    enable_rayleigh = FALSE
  )
  si_lf <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = dt,
    N_H = N_H, T_ref = T_ref, wtg = wtg,
    is_forward_step = FALSE, ra_coeff = 0.08,
    nd_diff = 6L, enable_dissipation = enable_diss,
    tau_diff_sec = tau_diff_sec, scalar_diff_ratio = 0.5,
    enable_rayleigh = FALSE
  )

  cat(sprintf("--- [%s (bc=%s, N_H=%d, wtg=%.3f)] ---\n", label, grid$bc, N_H, wtg))
  times <- c(0.0)
  snaps <- list(extract_diagnostics(state_0, base, grid, vgrid, N_H = N_H, wtg = wtg, p_surf_ref = p_surf_ref))
  s0 <- snaps[[1L]]
  cat(sprintf(
    "  Step %3d (t = %5.1f s): T-T_b in [%6.3f, %6.3f] K, w in [%6.3f, %6.3f] m/s, p' in [%7.4f, %7.4f] hPa\n",
    0L, 0.0, min(s0$T_star), max(s0$T_star), min(s0$w), max(s0$w),
    min(s0$p_prime) / 100.0, max(s0$p_prime) / 100.0
  ))

  t0 <- proc.time()[["elapsed"]]
  torch::with_no_grad({
    step1 <- step_forward_nh(state_0, base, si_euler, grid, vgrid)
    s_lag <- step1$state_lag
    s_cur <- step1$state_cur

    for (step in seq.int(2L, n_total)) {
      res <- step_leapfrog_nh(s_lag, s_cur, base, si_lf, grid, vgrid)
      s_lag <- res$state_lag
      s_cur <- res$state_cur

      if (step %% n_per_save == 0L) {
        t_cur <- step * dt
        sn <- extract_diagnostics(s_cur, base, grid, vgrid, N_H = N_H, wtg = wtg, p_surf_ref = p_surf_ref)
        times <- c(times, t_cur)
        snaps[[length(snaps) + 1L]] <- sn
        cat(sprintf(
          "  Step %3d (t = %5.1f s): T-T_b in [%6.3f, %6.3f] K, T-T_bar in [%6.3f, %6.3f] K, w in [%6.3f, %6.3f] m/s, max|u| = %5.3f m/s, p' in [%7.4f, %7.4f] hPa\n",
          step, t_cur,
          min(sn$T_star), max(sn$T_star),
          min(sn$T_prime), max(sn$T_prime),
          min(sn$w), max(sn$w),
          max(abs(sn$u)),
          min(sn$p_prime) / 100.0, max(sn$p_prime) / 100.0
        ))
      }
    }
  })
  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf("  Completed [%s] in %.2f s.\n\n", label, elapsed))
  list(times = times, snapshots = snaps, label = label)
}

plot_warm_bubble <- function(out_file, x_rel, sigma_full, res_tb, res_10km, res_cyc) {
  dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
  png(out_file, width = 2200, height = 1550, res = 200)
  on.exit(dev.off(), add = TRUE)

  k_vis <- which(sigma_full >= 0.825)
  y_sig_raw <- -sigma_full[k_vis]
  ord_y <- order(y_sig_raw)
  k_plot <- k_vis[ord_y]
  y_sig <- y_sig_raw[ord_y]

  draw_panel <- function(z_mat, breaks, cols, title_str, contour_levs, contour_lty = 1) {
    # z_mat is (K, I); image() expects (x = I, y = K)
    zm <- t(z_mat[k_plot, , drop = FALSE])
    z_clamped <- pmin(pmax(zm, min(breaks)), max(breaks))
    image(
      x = x_rel, y = y_sig, z = z_clamped,
      breaks = breaks, col = cols,
      xlim = c(-640, 640), ylim = c(-1.00, -0.83),
      xaxt = "n", yaxt = "n",
      xlab = "x - x_c [m]", ylab = expression(sigma),
      main = title_str, cex.main = 0.96, cex.lab = 0.92
    )
    axis(1, at = c(-600, -300, 0, 300, 600))
    axis(2, at = -c(0.96, 0.92, 0.88, 0.84), labels = c("0.96", "0.92", "0.88", "0.84"), las = 1)
    abline(h = -0.84, lty = 3, col = "gray45", lwd = 0.8)
    if (!is.null(contour_levs) && max(abs(zm)) > min(abs(contour_levs))) {
      contour(
        x = x_rel, y = y_sig, z = zm,
        levels = contour_levs, lty = contour_lty,
        add = TRUE, col = "gray20", lwd = 0.72, drawlabels = FALSE
      )
    }
    box()
  }

  draw_hbar <- function(breaks, cols, label_str, tick_at) {
    par(mar = c(2.6, 3.0, 1.2, 3.0))
    mids <- 0.5 * (breaks[-1] + breaks[-length(breaks)])
    image(
      x = mids, y = c(0, 1), z = matrix(mids, ncol = 1),
      breaks = breaks, col = cols,
      xlab = "", ylab = "", yaxt = "n", xaxt = "n",
      main = label_str, cex.main = 0.90
    )
    axis(1, at = tick_at, cex.axis = 0.86)
    box()
  }

  lay <- rbind(
    c(1, 1, 2, 2, 3, 3),
    c(4, 4, 5, 5, 6, 6),
    c(7, 7, 7, 8, 8, 8)
  )
  layout(lay, heights = c(1.0, 1.0, 0.28))
  par(oma = c(0.3, 0.4, 2.4, 0.4), mgp = c(2.1, 0.65, 0))

  it_end <- length(res_tb$times)
  t_min <- res_tb$times[it_end] / 60.0

  tp_breaks <- seq(-0.05, 0.55, by = 0.025)
  tp_cols <- hcl.colors(length(tp_breaks) - 1L, palette = "YlOrRd", rev = TRUE)
  tp_clevs <- seq(0.05, 0.50, by = 0.05)

  p_full_breaks <- seq(-0.05, 0.05, by = 0.0025)
  p_full_cols <- hcl.colors(length(p_full_breaks) - 1L, palette = "Blue-Red 3")
  keep_bins <- which(p_full_breaks[-1] <= 0.02501)
  p_breaks <- p_full_breaks[c(keep_bins, max(keep_bins) + 1L)]
  p_cols <- p_full_cols[keep_bins]
  p_clevs <- setdiff(seq(-0.05, 0.025, by = 0.005), 0.0)

  par(mar = c(3.2, 3.9, 2.4, 1.0))
  draw_panel(
    res_tb$snapshots[[it_end]]$T_star, tp_breaks, tp_cols,
    sprintf("(a) Specified BC (N_H=-1): T - T_b [K] @ %.0f min", t_min),
    tp_clevs, 1
  )
  draw_panel(
    res_10km$snapshots[[it_end]]$T_star, tp_breaks, tp_cols,
    sprintf("(b) Specified BC (10 km Avg, WTG=0.872): T - T_b @ %.0f min", t_min),
    tp_clevs, 1
  )
  draw_panel(
    res_cyc$snapshots[[it_end]]$T_star, tp_breaks, tp_cols,
    sprintf("(c) Cyclic BC (N_H=-1): T - T_b [K] @ %.0f min", t_min),
    tp_clevs, 1
  )

  draw_panel(
    res_tb$snapshots[[it_end]]$p_prime / 100.0, p_breaks, p_cols,
    sprintf("(d) Specified BC (N_H=-1): p' [hPa] @ %.0f min", t_min),
    p_clevs, ifelse(p_clevs < 0, 2, 1)
  )
  draw_panel(
    res_10km$snapshots[[it_end]]$p_prime / 100.0, p_breaks, p_cols,
    sprintf("(e) Specified BC (10 km Avg, WTG=0.872): p' [hPa] @ %.0f min", t_min),
    p_clevs, ifelse(p_clevs < 0, 2, 1)
  )
  draw_panel(
    res_cyc$snapshots[[it_end]]$p_prime / 100.0, p_breaks, p_cols,
    sprintf("(f) Cyclic BC (N_H=-1): p' [hPa] @ %.0f min", t_min),
    p_clevs, ifelse(p_clevs < 0, 2, 1)
  )

  draw_hbar(
    tp_breaks, tp_cols,
    "Temperature Perturbation T - T_b [K] (contour step = 0.05 K)",
    seq(-0.05, 0.55, by = 0.10)
  )
  draw_hbar(
    p_breaks, p_cols,
    "Non-Hydrostatic Pressure Perturbation p' = p - p_bar [hPa] (step = 0.005 hPa; dashed < 0)",
    seq(-0.05, 0.02, by = 0.01)
  )

  mtext(
    "nh2d Rising Warm Bubble Benchmark (Robert 1993; Juang 2000; Enomoto & Juang 2012)",
    outer = TRUE, cex = 1.12, font = 2, line = 0.6
  )
}

run_warm_bubble <- function(
  I = 128L,
  dx = 10.0,
  dt = 1.0,
  t_end = 720.0,
  save_interval = 180.0,
  dtheta_0 = 0.5,
  x_c = 640.0,
  z_c = 260.0,
  a_core = 50.0,
  s_decay = 100.0,
  theta_0 = 303.16,
  sigma_iso = 0.84,
  p_surf_ref = 1.0e5,
  wtg = 0.872,
  diffac = 3.0,
  out_dir = "examples/output_warm_bubble"
) {
  sigma_half <- build_juang2000_sigma_half()
  K <- length(sigma_half) - 1L
  vgrid <- init_vertical_grid(K = K, sigma_half = sigma_half)
  sf <- vgrid$sigma_full_num

  T_iso <- theta_0 * (sigma_iso^KAPPA)
  T_b_prof <- ifelse(sf >= sigma_iso, theta_0 * (sf^KAPPA), T_iso)

  grid_spec <- init_horizontal_grid(I = I, dx = dx, bc = "specified")
  grid_cyc <- init_horizontal_grid(I = I, dx = dx, bc = "cyclic")

  base_spec <- init_base_state(grid_spec, vgrid, T_b = T_b_prof, p_surf_ref = p_surf_ref)
  base_cyc <- init_base_state(grid_cyc, vgrid, T_b = T_b_prof, p_surf_ref = p_surf_ref)

  z_b_prof <- as.numeric(diagnose_geopotential(base_spec$T_b[, 1], phi_s = 0.0, vgrid = vgrid)) / GRAVITY
  r_dist <- sqrt(
    outer(rep(1.0, K), (grid_spec$x_num - x_c)^2) +
      outer((z_b_prof - z_c)^2, rep(1.0, I))
  )
  dtheta_init <- ifelse(
    r_dist <= a_core,
    dtheta_0,
    dtheta_0 * exp(-(((r_dist - a_core) / s_decay)^2))
  )
  T_pert_init <- dtheta_init * outer(sf^KAPPA, rep(1.0, I))

  state0_spec <- init_nh_state(grid_spec, vgrid, T_star = T_pert_init)
  state0_cyc <- init_nh_state(grid_cyc, vgrid, T_star = T_pert_init)

  cat(strrep("=", 80), "\n")
  cat(sprintf(
    "nh2d Rising Warm Bubble (Robert 1993; Juang 2000; Enomoto & Juang 2012)\nGrid: I = %d, K = %d (dx = %.1f m, Lx = %.0f m, dt = %.2f s, t_end = %.0f s)\n",
    I, K, dx, I * dx, dt, t_end
  ))
  cat(strrep("=", 80), "\n\n")

  res_tb <- run_warm_case(
    state0_spec, base_spec, grid_spec, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = -1L, wtg = 0.0, diffac = diffac,
    p_surf_ref = p_surf_ref, label = "Case 1: RSM Default (T_bar = T_b)"
  )
  res_10km <- run_warm_case(
    state0_spec, base_spec, grid_spec, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = 0L, wtg = wtg, diffac = diffac,
    p_surf_ref = p_surf_ref, label = "Case 2: Simulated 10 km Domain Avg"
  )
  res_cyc <- run_warm_case(
    state0_cyc, base_cyc, grid_cyc, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = -1L, wtg = 0.0, diffac = diffac,
    p_surf_ref = p_surf_ref, label = "Case 3: Cyclic BC (T_bar = T_b)"
  )

  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  rds_path <- file.path(out_dir, "warm_bubble_results.rds")
  saveRDS(
    list(
      x = grid_spec$x_num,
      x_c = x_c,
      sigma_full = sf,
      z_base = z_b_prof,
      T_base = T_b_prof,
      rsm_default = res_tb,
      tdav_10km = res_10km,
      cyclic = res_cyc
    ),
    file = rds_path
  )
  cat("Saved warm bubble results to:", rds_path, "\n")

  x_rel <- grid_spec$x_num - x_c
  plot_warm_bubble("examples/warm_bubble.png", x_rel, sf, res_tb, res_10km, res_cyc)
  plot_warm_bubble("docs/figures/warm_bubble.png", x_rel, sf, res_tb, res_10km, res_cyc)
  cat("Saved figures to examples/warm_bubble.png and docs/figures/warm_bubble.png\n")
}

# Parse optional CLI arguments (--t-end=720 --dt=1.0)
if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  t_end <- 720.0
  save_interval <- 180.0
  dt <- 1.0
  for (a in args) {
    if (grepl("^--t-end=", a)) t_end <- as.numeric(sub("^--t-end=", "", a))
    if (grepl("^--save-interval=", a)) save_interval <- as.numeric(sub("^--save-interval=", "", a))
    if (grepl("^--dt=", a)) dt <- as.numeric(sub("^--dt=", "", a))
  }
  save_interval <- min(save_interval, t_end)
  run_warm_bubble(dt = dt, t_end = t_end, save_interval = save_interval)
}
