#!/usr/bin/env Rscript
# Demonstration of Double-Backward JVP, Adjoint Test, Taylor Test, and
# Adjoint Sensitivity Analysis for nh2d (Base R + torch for R)

if (requireNamespace("nh2d", quietly = TRUE)) {
  library(nh2d)
} else if (requireNamespace("pkgload", quietly = TRUE)) {
  pkgload::load_all(if (file.exists("DESCRIPTION")) "." else "..", quiet = TRUE)
} else {
  stop("Install nh2d (R CMD INSTALL .) or install pkgload.")
}

set.seed(514)
torch::torch_manual_seed(514)

cat("=== nh2d Adjoint, Taylor, and Sensitivity Demonstration ===\n\n")

# 1. Setup a 2D rising thermal bubble (K = 30, I = 48) for fast AD demonstration
vgrid <- init_vertical_grid(K = 30L)
T_b <- 300.0 * (vgrid$sigma_full_num^KAPPA)
z_b <- as.numeric(diagnose_geopotential(as_f64_tensor(T_b), phi_s = 0.0, vgrid = vgrid)) / GRAVITY

build_demo_setup <- function(bc, n_steps = 10L) {
  grid <- init_horizontal_grid(I = 48L, dx = 100.0, bc = bc)
  base <- init_base_state(grid, vgrid, T_b = T_b)
  x_c <- 0.5 * grid$Lx
  r2 <- outer((z_b - 2500.0)^2 / 1200.0^2, rep(1.0, grid$I)) +
    outer(rep(1.0, vgrid$K), (grid$x_num - x_c)^2 / 800.0^2)
  T_pert <- 1.0 * exp(-r2)
  u_pert <- outer(sin(pi * vgrid$sigma_full_num), 1.5 * sin(2.0 * pi * grid$x_num / grid$Lx))
  state_0 <- init_nh_state(grid, vgrid, u_star = u_pert, T_star = T_pert)
  if (bc == "cyclic") {
    state_0$u_mean <- torch::torch_full(c(vgrid$K), 2.5, dtype = torch::torch_float64())
  }
  si_e <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = 1.0, N_H = -1L, T_ref = T_b,
    is_forward_step = TRUE, nd_diff = 4L, enable_dissipation = TRUE,
    tau_diff_sec = 30.0, scalar_diff_ratio = 0.5
  )
  si_lf <- build_si_matrices_nh(
    grid = grid, vgrid = vgrid, dt = 1.0, N_H = -1L, T_ref = T_b,
    is_forward_step = FALSE, nd_diff = 4L, enable_dissipation = TRUE,
    tau_diff_sec = 30.0, scalar_diff_ratio = 0.5
  )
  model_fn <- function(s0) {
    integrate_nh_dynamics(
      state_0 = s0, base = base, grid = grid, vgrid = vgrid,
      dt = 1.0, n_steps = n_steps,
      si_mats_euler = si_e, si_mats_lf = si_lf
    )$state_cur
  }
  list(grid = grid, base = base, state_0 = state_0, model_fn = model_fn)
}

# 2. Adjoint tests for specified and cyclic BCs
cat("--- 1. Discrete Adjoint Identity Test: <M dx, y_hat> == <dx, M^T y_hat> ---\n")
adj_rows <- list()
for (bc in c("specified", "cyclic")) {
  setup <- build_demo_setup(bc, n_steps = 10L)
  dx <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1e-2)
  y_hat <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1.0)
  adj <- adjoint_test(setup$model_fn, setup$state_0, dx, y_hat)
  cat(sprintf(
    "  bc = %-9s | LHS = %+.12e | RHS = %+.12e | rel_err = %.3e\n",
    bc, adj$lhs, adj$rhs, adj$rel_err
  ))
  adj_rows[[bc]] <- adj
}

# 3. Taylor tests for specified and cyclic BCs
cat("\n--- 2. Taylor Verification Tests (JVP via double-backward & Adjoint gradient) ---\n")
tt_results <- list()
eps_seq <- 10^seq(-1, -7, by = -1)
for (bc in c("specified", "cyclic")) {
  setup <- build_demo_setup(bc, n_steps = 10L)
  dx <- state_randn_like(setup$state_0, grid = setup$grid, scale = 1.0)
  dx$delta_spec <- dx$delta_spec * 1e-3
  dx$T_spec <- dx$T_spec * 1.0
  dx$pi_spec <- dx$pi_spec * 1e-4
  dx$w_spec <- dx$w_spec * 1e-1
  dx$q_prime_spec <- dx$q_prime_spec * 1e-4
  dx$u_mean <- dx$u_mean * 1.0

  tt <- taylor_test(setup$model_fn, setup$state_0, dx, epsilons = eps_seq)
  tt_results[[bc]] <- tt
  cat(sprintf("\n  [bc = %s]\n", bc))
  print(tt, digits = 5, row.names = FALSE)
}

# 4. Physical Adjoint Sensitivity of Final Vertical Kinetic Energy to Initial T*(x, sigma)
cat("\n--- 3. Adjoint Sensitivity: d(0.5 * sum(w_final^2)) / dT*(x, sigma, t=0) ---\n")
setup_sens <- build_demo_setup("specified", n_steps = 30L)
T_init_grid <- spec_to_grid(setup_sens$state_0$T_spec, setup_sens$grid, "c")$detach()$requires_grad_(TRUE)

cost_fn <- function(T_g) {
  s0 <- setup_sens$state_0
  s0$T_spec <- grid_to_spec(T_g, setup_sens$grid, "c")
  s_end <- setup_sens$model_fn(s0)
  w_end <- spec_to_grid(s_end$w_spec, setup_sens$grid, "c")
  (w_end * w_end)$sum() * 0.5
}

J_val <- cost_fn(T_init_grid)
dJ_dT <- torch::autograd_grad(J_val, T_init_grid)[[1L]]
sens_mat <- as.matrix(dJ_dT$detach())
T_init_mat <- as.matrix(T_init_grid$detach())
cat(sprintf(
  "  Final J = 0.5 * sum(w^2) = %.6e | sensitivity dJ/dT0 in [%.3e, %.3e]\n",
  as.numeric(J_val$detach()), min(sens_mat), max(sens_mat)
))

# 5. Plot Taylor convergence and Adjoint sensitivity using base R graphics + hcl.colors()
plot_ad_demo <- function(out_file) {
  dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
  png(out_file, width = 2000, height = 900, res = 180)
  on.exit(dev.off(), add = TRUE)

  par(mfrow = c(1, 2), mar = c(4.2, 4.4, 2.8, 1.5), mgp = c(2.4, 0.7, 0))

  # Left panel: Taylor test log-log convergence (specified & cyclic)
  tt_s <- tt_results[["specified"]]
  tt_c <- tt_results[["cyclic"]]
  cols_line <- hcl.colors(4, palette = "Dark 3")

  plot(
    tt_s$eps, tt_s$jvp_fwd_rel_err,
    log = "xy", type = "b", pch = 16, lwd = 2, col = cols_line[1],
    xlim = rev(range(eps_seq)), ylim = c(1e-13, 1e0),
    xlab = expression(paste("Perturbation step size ", epsilon)),
    ylab = "Relative Taylor error",
    main = "(a) JVP & Adjoint Taylor Test Convergence"
  )
  lines(tt_s$eps, tt_s$jvp_ctr_rel_err, type = "b", pch = 17, lwd = 2, col = cols_line[2])
  lines(tt_c$eps, tt_c$jvp_fwd_rel_err, type = "b", pch = 1, lty = 2, lwd = 1.8, col = cols_line[3])
  lines(tt_c$eps, tt_c$jvp_ctr_rel_err, type = "b", pch = 2, lty = 2, lwd = 1.8, col = cols_line[4])
  # Reference O(eps) and O(eps^2) slopes
  lines(eps_seq, 5e-3 * eps_seq, lty = 3, col = "gray40", lwd = 1.2)
  lines(eps_seq, 5e-5 * eps_seq^2, lty = 3, col = "gray60", lwd = 1.2)
  legend(
    "bottomleft",
    legend = c(
      "Specified BC: JVP fwd O(eps)",
      "Specified BC: JVP ctr O(eps^2)",
      "Cyclic BC: JVP fwd O(eps)",
      "Cyclic BC: JVP ctr O(eps^2)",
      "Ref slopes O(eps), O(eps^2)"
    ),
    col = c(cols_line, "gray40"),
    pch = c(16, 17, 1, 2, NA),
    lty = c(1, 1, 2, 2, 3),
    lwd = c(2, 2, 1.8, 1.8, 1.2),
    bty = "n", cex = 0.80
  )
  grid()

  # Right panel: Adjoint sensitivity dJ/dT*(x, sigma, t=0)
  x_rel <- setup_sens$grid$x_num - 0.5 * setup_sens$grid$Lx
  y_sig <- -rev(vgrid$sigma_full_num)
  k_ord <- rev(seq_len(vgrid$K))
  z_plot <- t(sens_mat[k_ord, , drop = FALSE])
  z_lim <- max(abs(z_plot))
  brks <- seq(-z_lim, z_lim, length.out = 33L)
  pal <- hcl.colors(length(brks) - 1L, palette = "Blue-Red 3")

  image(
    x = x_rel, y = y_sig, z = z_plot,
    breaks = brks, col = pal,
    xlab = "x - x_c [m]", ylab = expression(sigma),
    yaxt = "n",
    main = expression(paste("(b) Adjoint Sensitivity ", partialdiff, "J / ", partialdiff, "T*(x, ", sigma, ", 0)"))
  )
  axis(2, at = -c(0.9, 0.7, 0.5, 0.3, 0.1), labels = c("0.9", "0.7", "0.5", "0.3", "0.1"), las = 1)
  contour(
    x = x_rel, y = y_sig, z = t(T_init_mat[k_ord, , drop = FALSE]),
    levels = c(0.2, 0.5, 0.8), col = "gray15", lwd = 1.0, add = TRUE
  )
  box()
}

plot_ad_demo("examples/adjoint_taylor_demo.png")
plot_ad_demo("docs/figures/adjoint_taylor_demo.png")
cat("\nSaved figures to examples/adjoint_taylor_demo.png and docs/figures/adjoint_taylor_demo.png\n")
