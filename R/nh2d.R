# Single entry-point loader for nh2d
# Usage: source("R/nh2d.R") from repository root, or source("../R/nh2d.R") from subdirectories.

if (!requireNamespace("torch", quietly = TRUE)) {
  stop("Package 'torch' is required for nh2d.")
}
suppressPackageStartupMessages(library(torch))
torch_set_default_dtype(torch_float64())

local({
  this_file <- NULL
  for (i in rev(seq_len(sys.nframe()))) {
    env <- sys.frame(i)
    if (!is.null(env$ofile)) {
      this_file <- env$ofile
      break
    }
  }
  r_dir <- if (!is.null(this_file)) {
    dirname(normalizePath(this_file))
  } else if (dir.exists("R")) {
    normalizePath("R")
  } else if (dir.exists("../R")) {
    normalizePath("../R")
  } else {
    stop("Cannot locate nh2d R/ directory.")
  }

  for (f in c("constants.R", "vertical.R", "grid.R", "dynamics.R", "autograd.R")) {
    source(file.path(r_dir, f), local = FALSE)
  }
})
