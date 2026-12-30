#!/usr/bin/env Rscript
# 2D Non-Hydrostatic Cold Bubble / Density Current Benchmark
# (Straka et al. 1993; Juang 2000; Enomoto & Juang 2012)
# Compares:
#   1) RSM Default: T_bar = T_b (N_H = -1, specified BC)
#   2) Domain-Averaged T_bar: TDAV (N_H = 0, wtg = 0.0, specified BC)
#   3) Cyclic BC: Domain-Averaged T_bar (N_H = 0, wtg = 0.0, cyclic BC)
# Visualization uses strictly base R graphics and hcl.colors() perceptual palettes.

if (requireNamespace("nh2d", quietly = TRUE)) {
  library(nh2d)
} else if (requireNamespace("pkgload", quietly = TRUE)) {
  pkgload::load_all(if (file.exists("DESCRIPTION")) "." else "..", quiet = TRUE)
} else {
  stop("Install nh2d (R CMD INSTALL .) or install pkgload.")
}

#' Construct the 70-layer stretched sigma_half profile of Straka / Juang (2000)
build_straka_sigma_half <- function() {
  ds_upper_04_to_top <- seq(0.02, 0.06, length.out = 10L)
  ds_upper_top_to_04 <- rev(ds_upper_04_to_top)
  ds_lower <- rep(0.01, 60L)
  ds_all <- c(ds_upper_top_to_04, ds_lower)
  sh <- c(0.0, cumsum(ds_all))
  sh[11L] <- 0.40
  sh[length(sh)] <- 1.0
  sh
}

run_cold_case <- function(
  state_0, base, grid, vgrid, T_ref,
  dt, t_end, save_interval,
  N_H, wtg, diffac, nd_diff, p_surf_ref, label
) {
  n_total <- as.integer(round(t_end / dt))
  n_per_save <- as.integer(round(save_interval / dt))
  enable_diss <- (diffac > 0.0)
  tau_diff_sec <- if (enable_diss) diffac * dt else 300.0

  si_euler <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = dt,
    N_H = N_H, T_ref = T_ref, wtg = wtg,
    is_forward_step = TRUE, ra_coeff = 0.08,
    nd_diff = nd_diff, enable_dissipation = enable_diss,
    tau_diff_sec = tau_diff_sec, scalar_diff_ratio = 0.5,
    enable_rayleigh = FALSE
  )
  si_lf <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = dt,
    N_H = N_H, T_ref = T_ref, wtg = wtg,
    is_forward_step = FALSE, ra_coeff = 0.08,
    nd_diff = nd_diff, enable_dissipation = enable_diss,
    tau_diff_sec = tau_diff_sec, scalar_diff_ratio = 0.5,
    enable_rayleigh = FALSE
  )

  cat(sprintf("--- [%s (bc=%s, N_H=%d, wtg=%.3f)] ---\n", label, grid$bc, N_H, wtg))
  times <- c(0.0)
  snaps <- list(extract_diagnostics(state_0, base, grid, vgrid, N_H = N_H, wtg = wtg, p_surf_ref = p_surf_ref))
  s0 <- snaps[[1L]]
  cat(sprintf(
    "  Step %3d (t = %5.1f s): theta' in [%6.2f, %5.2f] K, T-T_b in [%6.2f, %5.2f] K, p' in [%6.2f, %5.2f] hPa\n",
    0L, 0.0, min(s0$theta_pert), max(s0$theta_pert),
    min(s0$T_star), max(s0$T_star),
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
          "  Step %3d (t = %5.1f s): theta' in [%6.2f, %5.2f] K, w in [%6.2f, %6.2f] m/s, max|u| = %5.2f m/s, p' in [%6.2f, %5.2f] hPa\n",
          step, t_cur,
          min(sn$theta_pert), max(sn$theta_pert),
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

plot_cold_bubble <- function(out_file, x_rel, sigma_full, res_tb, res_tdav, res_cyc) {
  dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
  png(out_file, width = 2300, height = 1950, res = 200)
  on.exit(dev.off(), add = TRUE)

  i_vis <- which(x_rel >= -50.0 & x_rel <= 19250.0)
  x_sub <- x_rel[i_vis]
  k_vis <- which(sigma_full >= 0.475)
  y_sig_raw <- -sigma_full[k_vis]
  ord_y <- order(y_sig_raw)
  k_plot <- k_vis[ord_y]
  y_sig <- y_sig_raw[ord_y]

  draw_panel <- function(z_mat, breaks, cols, title_str, contour_levs = NULL, contour_lty = 1) {
    zm <- t(z_mat[k_plot, i_vis, drop = FALSE])
    z_clamped <- pmin(pmax(zm, min(breaks)), max(breaks))
    image(
      x = x_sub, y = y_sig, z = z_clamped,
      breaks = breaks, col = cols,
      xlim = c(0, 19200), ylim = c(-1.00, -0.48),
      xaxt = "n", yaxt = "n",
      xlab = "x - x_c [m]", ylab = expression(sigma),
      main = title_str, cex.main = 0.96, cex.lab = 0.92
    )
    axis(1, at = seq(0, 18000, by = 3000))
    axis(2, at = -c(0.9, 0.8, 0.7, 0.6, 0.5), labels = c("0.9", "0.8", "0.7", "0.6", "0.5"), las = 1)
    if (!is.null(contour_levs) && max(abs(zm)) > min(abs(contour_levs))) {
      contour(
        x = x_sub, y = y_sig, z = zm,
        levels = contour_levs, lty = contour_lty,
        add = TRUE, col = "gray20", lwd = 0.70, drawlabels = FALSE
      )
    }
    box()
  }

  draw_hbar <- function(breaks, cols, label_str, tick_at) {
    par(mar = c(2.6, 2.2, 1.2, 2.2))
    mids <- 0.5 * (breaks[-1] + breaks[-length(breaks)])
    image(
      x = mids, y = c(0, 1), z = matrix(mids, ncol = 1),
      breaks = breaks, col = cols,
      xlab = "", ylab = "", yaxt = "n", xaxt = "n",
      main = label_str, cex.main = 0.88
    )
    axis(1, at = tick_at, cex.axis = 0.84)
    box()
  }

  lay <- rbind(
    c(1, 1, 1, 2, 2, 2),
    c(3, 3, 3, 4, 4, 4),
    c(5, 5, 5, 6, 6, 6),
    c(7, 7, 8, 8, 9, 9)
  )
  layout(lay, heights = c(1.0, 1.0, 1.0, 0.30))
  par(oma = c(0.3, 0.4, 2.4, 0.4), mgp = c(2.1, 0.65, 0))

  it_5m <- which.min(abs(res_tdav$times - 300.0))
  it_10m <- which.min(abs(res_tdav$times - 600.0))
  it_end <- length(res_tdav$times)
  t_end_m <- res_tdav$times[it_end] / 60.0

  th_breaks <- seq(-16.0, 0.5, by = 0.5)
  th_cols <- hcl.colors(length(th_breaks) - 1L, palette = "YlGnBu")
  th_clevs <- seq(-15.0, -1.0, by = 1.0)

  p_full_breaks <- seq(-5.5, 5.5, by = 0.25)
  p_full_cols <- hcl.colors(length(p_full_breaks) - 1L, palette = "Blue-Red 3")
  keep_p <- which(p_full_breaks[-1] <= 3.501)
  p_breaks <- p_full_breaks[c(keep_p, max(keep_p) + 1L)]
  p_cols <- p_full_cols[keep_p]
  p_clevs <- setdiff(seq(-5.5, 3.5, by = 0.5), 0.0)

  u_breaks <- seq(-28.0, 28.0, by = 2.0)
  u_cols <- hcl.colors(length(u_breaks) - 1L, palette = "Purple-Green")
  w_clevs <- setdiff(seq(-18.0, 16.0, by = 2.0), 0.0)

  par(mar = c(3.1, 3.8, 2.3, 1.0))

  # Row 1: Evolution at t = 5 min & 10 min (TDAV)
  draw_panel(
    res_tdav$snapshots[[it_5m]]$theta_pert, th_breaks, th_cols,
    sprintf("(a) Density Current @ %.0f min: theta' [K] (dotted: t = 0)", res_tdav$times[it_5m] / 60.0),
    th_clevs, 1
  )
  contour(
    x = x_sub, y = y_sig, z = t(res_tdav$snapshots[[1L]]$theta_pert[k_plot, i_vis, drop = FALSE]),
    levels = c(-14, -10, -6, -2), lty = 3, lwd = 1.1, col = "firebrick4",
    add = TRUE, drawlabels = FALSE
  )
  draw_panel(
    res_tdav$snapshots[[it_10m]]$theta_pert, th_breaks, th_cols,
    sprintf("(b) KH Rotor Roll-up @ %.0f min: theta' [K]", res_tdav$times[it_10m] / 60.0),
    th_clevs, 1
  )

  # Row 2: Final theta' (RSM Default vs TDAV vs Cyclic)
  draw_panel(
    res_tb$snapshots[[it_end]]$theta_pert, th_breaks, th_cols,
    sprintf("(c) Specified BC (N_H=-1): theta' [K] @ %.0f min", t_end_m),
    th_clevs, 1
  )
  draw_panel(
    res_tdav$snapshots[[it_end]]$theta_pert, th_breaks, th_cols,
    sprintf("(d) Specified BC (TDAV, N_H=0): theta' [K] @ %.0f min", t_end_m),
    th_clevs, 1
  )

  # Row 3: Final p' (TDAV) and Outflow (u shaded + w contours, Cyclic BC)
  draw_panel(
    res_tdav$snapshots[[it_end]]$p_prime / 100.0, p_breaks, p_cols,
    sprintf("(e) Specified BC (TDAV, N_H=0): p' [hPa] @ %.0f min", t_end_m),
    p_clevs, ifelse(p_clevs < 0, 2, 1)
  )
  draw_panel(
    res_cyc$snapshots[[it_end]]$u, u_breaks, u_cols,
    sprintf("(f) Cyclic BC (TDAV, N_H=0): u [m/s] & w (2 m/s) @ %.0f min", t_end_m),
    NULL
  )
  contour(
    x = x_sub, y = y_sig, z = t(res_cyc$snapshots[[it_end]]$w[k_plot, i_vis, drop = FALSE]),
    levels = w_clevs, lty = ifelse(w_clevs < 0, 2, 1), lwd = 0.85,
    col = "gray15", add = TRUE, drawlabels = FALSE
  )

  # Colorbars
  draw_hbar(th_breaks, th_cols, "Potential Temp. Perturbation theta' [K] (step = 1 K)", seq(-16, 0, by = 4))
  draw_hbar(p_breaks, p_cols, "Non-Hydrostatic p' = p - p_bar [hPa] (step = 0.5 hPa)", seq(-5, 3, by = 2))
  draw_hbar(u_breaks, u_cols, "Outflow Wind u [m/s] (w contours: 2 m/s, dashed < 0)", seq(-28, 28, by = 14))

  mtext(
    "nh2d Straka et al. (1993) Cold Bubble / Density Current (Juang 2000; Enomoto & Juang 2012)",
    outer = TRUE, cex = 1.12, font = 2, line = 0.6
  )
}

run_cold_bubble <- function(
  I = 512L,
  dx = 100.0,
  dt = 1.0,
  t_end = 900.0,
  save_interval = 300.0,
  dT_min = -15.0,
  z_c = 3000.0,
  x_r = 4000.0,
  z_r = 2000.0,
  theta_0 = 300.0,
  z_iso = 6000.0,
  p_surf_ref = 1.0e5,
  diffac = 3.0,
  nd_diff = 4L,
  out_dir = "examples/output_cold_bubble"
) {
  sigma_half <- build_straka_sigma_half()
  K <- length(sigma_half) - 1L
  vgrid <- init_vertical_grid(K = K, sigma_half = sigma_half)
  sf <- vgrid$sigma_full_num

  T_iso <- theta_0 - (GRAVITY / CP_DRY) * z_iso
  sigma_iso <- (T_iso / theta_0)^(1.0 / KAPPA)
  T_b_prof <- ifelse(sf >= sigma_iso, theta_0 * (sf^KAPPA), T_iso)

  grid_spec <- init_horizontal_grid(I = I, dx = dx, bc = "specified")
  grid_cyc <- init_horizontal_grid(I = I, dx = dx, bc = "cyclic")
  x_c <- 0.5 * grid_spec$Lx

  base_spec <- init_base_state(grid_spec, vgrid, T_b = T_b_prof, p_surf_ref = p_surf_ref)
  base_cyc <- init_base_state(grid_cyc, vgrid, T_b = T_b_prof, p_surf_ref = p_surf_ref)

  z_b_prof <- as.numeric(diagnose_geopotential(base_spec$T_b[, 1], phi_s = 0.0, vgrid = vgrid)) / GRAVITY
  L_dist <- sqrt(
    outer(rep(1.0, K), ((grid_spec$x_num - x_c) / x_r)^2) +
      outer(((z_b_prof - z_c) / z_r)^2, rep(1.0, I))
  )
  dT_init <- ifelse(L_dist <= 1.0, 0.5 * dT_min * (cos(pi * L_dist) + 1.0), 0.0)

  state0_spec <- init_nh_state(grid_spec, vgrid, T_star = dT_init)
  state0_cyc <- init_nh_state(grid_cyc, vgrid, T_star = dT_init)

  cat(strrep("=", 82), "\n")
  cat(sprintf(
    "nh2d Cold Bubble / Density Current (Straka et al. 1993; Juang 2000; Enomoto & Juang 2012)\nGrid: I = %d, K = %d (dx = %.1f m, Lx = %.0f m, dt = %.2f s, t_end = %.0f s)\n",
    I, K, dx, I * dx, dt, t_end
  ))
  cat(strrep("=", 82), "\n\n")

  res_tb <- run_cold_case(
    state0_spec, base_spec, grid_spec, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = -1L, wtg = 0.0,
    diffac = diffac, nd_diff = nd_diff, p_surf_ref = p_surf_ref,
    label = "Case 1: RSM Default (T_bar = T_b)"
  )
  res_tdav <- run_cold_case(
    state0_spec, base_spec, grid_spec, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = 0L, wtg = 0.0,
    diffac = diffac, nd_diff = nd_diff, p_surf_ref = p_surf_ref,
    label = "Case 2: Domain-Averaged T_bar (TDAV)"
  )
  res_cyc <- run_cold_case(
    state0_cyc, base_cyc, grid_cyc, vgrid, T_b_prof,
    dt, t_end, save_interval, N_H = 0L, wtg = 0.0,
    diffac = diffac, nd_diff = nd_diff, p_surf_ref = p_surf_ref,
    label = "Case 3: Cyclic BC (TDAV)"
  )

  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  rds_path <- file.path(out_dir, "cold_bubble_results.rds")
  saveRDS(
    list(
      x = grid_spec$x_num,
      x_c = x_c,
      sigma_full = sf,
      z_base = z_b_prof,
      T_base = T_b_prof,
      rsm_default = res_tb,
      tdav = res_tdav,
      cyclic = res_cyc
    ),
    file = rds_path
  )
  cat("Saved cold bubble results to:", rds_path, "\n")

  x_rel <- grid_spec$x_num - x_c
  plot_cold_bubble("examples/cold_bubble.png", x_rel, sf, res_tb, res_tdav, res_cyc)
  plot_cold_bubble("docs/figures/cold_bubble.png", x_rel, sf, res_tb, res_tdav, res_cyc)
  cat("Saved figures to examples/cold_bubble.png and docs/figures/cold_bubble.png\n")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  t_end <- 900.0
  save_interval <- 300.0
  dt <- 1.0
  for (a in args) {
    if (grepl("^--t-end=", a)) t_end <- as.numeric(sub("^--t-end=", "", a))
    if (grepl("^--save-interval=", a)) save_interval <- as.numeric(sub("^--save-interval=", "", a))
    if (grepl("^--dt=", a)) dt <- as.numeric(sub("^--dt=", "", a))
  }
  save_interval <- min(save_interval, t_end)
  run_cold_bubble(dt = dt, t_end = t_end, save_interval = save_interval)
}
