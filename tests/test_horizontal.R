library(testthat)
if (file.exists("R/nh2d.R")) source("R/nh2d.R") else source("../R/nh2d.R")

test_that("Specified BC (DCT-II / DST-II) transforms, derivatives, and div/u inversion reach machine precision", {
  set.seed(514)
  I <- 32L
  dx <- 50.0
  grid <- init_horizontal_grid(I = I, dx = dx, bc = "specified", Nx = I - 1L)

  # Orthonormality: Cx %*% t(Cx) = I_M, Sx[2:M,] %*% t(Sx[2:M,]) = I_{M-1}
  Cx <- as.matrix(grid$Cx)
  Sx <- as.matrix(grid$Sx)
  expect_lt(max(abs(Cx %*% t(Cx) - diag(grid$M))), 1e-14)
  expect_lt(max(abs(Sx[2:grid$M, ] %*% t(Sx[2:grid$M, ]) - diag(grid$M - 1L))), 1e-14)

  # Round-trip grid <-> spec
  f_grid <- torch::torch_randn(c(5L, I), dtype = torch::torch_float64())
  f_back <- spec_to_grid(grid_to_spec(f_grid, grid, "c"), grid, "c")
  expect_lt(as.numeric((f_back - f_grid)$abs()$max()), 1e-14)

  # Exact spectral derivative of cos(k_m * x) -> -k_m * sin(k_m * x)
  m_test <- 5L
  km <- m_test * pi / grid$Lx
  cos_wave <- as_f64_tensor(cos(km * grid$x_num))
  sin_exact <- as_f64_tensor(-km * sin(km * grid$x_num))
  df_dx <- spec_dx_to_grid(grid_to_spec(cos_wave, grid, "c"), grid)
  expect_lt(as.numeric((df_dx - sin_exact)$abs()$max()), 1e-13)

  # Exact u <-> delta_spec round-trip on band-limited sine field
  u_exact <- as_f64_tensor(rbind(
    sin(3.0 * pi * grid$x_num / grid$Lx) + 0.5 * sin(7.0 * pi * grid$x_num / grid$Lx),
    -0.8 * sin(2.0 * pi * grid$x_num / grid$Lx)
  ))
  ud <- u_to_div_spec(u_exact, grid)
  expect_equal(as.numeric(ud$u_mean$abs()$max()), 0.0)
  u_back <- div_spec_to_u(ud$delta_spec, grid, u_mean = ud$u_mean)
  expect_lt(as.numeric((u_back - u_exact)$abs()$max()), 1e-14)
})

test_that("Cyclic BC (real Fourier) transforms, derivatives, and div/u + u_mean inversion reach machine precision", {
  set.seed(514)
  I <- 32L
  dx <- 50.0
  grid <- init_horizontal_grid(I = I, dx = dx, bc = "cyclic", Nx = 12L)

  # Orthonormality: Fx %*% t(Fx) = I_M
  Fx <- as.matrix(grid$Cx)
  expect_lt(max(abs(Fx %*% t(Fx) - diag(grid$M))), 1e-14)

  # Exact round-trip on band-limited periodic function
  m1 <- 3L
  m2 <- 7L
  k1 <- 2.0 * pi * m1 / grid$Lx
  k2 <- 2.0 * pi * m2 / grid$Lx
  f_exact <- as_f64_tensor(1.7 + 2.3 * cos(k1 * grid$x_num) - 1.1 * sin(k2 * grid$x_num))
  f_spec <- grid_to_spec(f_exact, grid, "c")
  f_back <- spec_to_grid(f_spec, grid, "c")
  expect_lt(as.numeric((f_back - f_exact)$abs()$max()), 1e-14)

  # Exact spectral derivative
  df_exact <- as_f64_tensor(-2.3 * k1 * sin(k1 * grid$x_num) - 1.1 * k2 * cos(k2 * grid$x_num))
  df_num <- spec_dx_to_grid(f_spec, grid)
  expect_lt(as.numeric((df_num - df_exact)$abs()$max()), 1e-13)

  # Exact u <-> (delta_spec, u_mean) round-trip including nonzero mean flow
  u_exact <- as_f64_tensor(rbind(
    5.5 + 1.2 * cos(k1 * grid$x_num) + 0.7 * sin(k2 * grid$x_num),
    -3.2 + 0.4 * sin(k1 * grid$x_num)
  ))
  ud <- u_to_div_spec(u_exact, grid)
  expect_lt(abs(as.numeric(ud$u_mean[1]) - 5.5), 1e-14)
  expect_lt(abs(as.numeric(ud$u_mean[2]) + 3.2), 1e-14)
  u_back <- div_spec_to_u(ud$delta_spec, grid, u_mean = ud$u_mean)
  expect_lt(as.numeric((u_back - u_exact)$abs()$max()), 1e-14)
})

test_that("Hydrostatic temperature filter preserves sum T_bar + T_prime == T and handles wtg", {
  for (bc in c("specified", "cyclic")) {
    grid <- init_horizontal_grid(I = 32L, dx = 100.0, bc = bc)
    T_g <- torch::torch_randn(c(6L, 32L), dtype = torch::torch_float64())
    T_sp <- grid_to_spec(T_g, grid, "c")

    # N_H = -1 -> T_bar == 0
    f_m1 <- filter_hydrostatic_temperature(T_sp, grid, N_H = -1L, space = "spec")
    expect_equal(as.numeric(f_m1$T_bar$abs()$max()), 0.0)
    expect_lt(as.numeric((f_m1$T_prime - T_sp)$abs()$max()), 1e-15)

    # N_H = 0, wtg = 0.872 -> T_bar = (1 - 0.872) * domain mean
    f_wtg <- filter_hydrostatic_temperature(T_g, grid, N_H = 0L, space = "grid", wtg = 0.872)
    expect_lt(as.numeric((f_wtg$T_bar + f_wtg$T_prime - T_g)$abs()$max()), 1e-14)
    expected_mean <- T_g$mean(dim = 2L, keepdim = TRUE)$expand_as(T_g) * (1.0 - 0.872)
    expect_lt(as.numeric((f_wtg$T_bar - expected_mean)$abs()$max()), 1e-14)
  }
})
