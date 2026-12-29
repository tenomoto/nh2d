#!/usr/bin/env Rscript
# Run all nh2d unit, dynamics, adjoint, and Taylor tests

library(testthat)

test_files <- c(
  "tests/test_vertical.R",
  "tests/test_horizontal.R",
  "tests/test_dynamics.R",
  "tests/test_autograd.R"
)

cat("=== Running nh2d Test Suite ===\n")
all_ok <- TRUE
for (tf in test_files) {
  cat(sprintf("\n--- %s ---\n", tf))
  res <- test_file(tf, reporter = "summary")
  df <- as.data.frame(res)
  if (any(df$failed > 0L) || any(df$error)) {
    all_ok <- FALSE
  }
}

if (!all_ok) {
  stop("One or more nh2d tests failed!")
}
cat("\n=== All nh2d tests PASSED ===\n")
