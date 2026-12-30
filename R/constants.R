# Physical constants and FP64 tensor helpers for nh2d
# SI units (Juang 2000; Enomoto et al. 2008; Enomoto & Juang 2012)

#' Physical Constants for nh2d
#'
#' Standard dry-air thermodynamic and gravitational constants (SI units) used
#' across `nh2d`. Available both as individual exported constants and grouped
#' in the named list `nh2d_constants`.
#'
#' @format Numeric scalar constants (and a named list `nh2d_constants`
#'   containing all seven values):
#' \describe{
#'   \item{GRAVITY}{Gravitational acceleration \eqn{g = 9.80665} m s\eqn{^{-2}}.}
#'   \item{R_DRY}{Gas constant for dry air \eqn{R_d = 287.04} J kg\eqn{^{-1}} K\eqn{^{-1}}.}
#'   \item{CP_DRY}{Specific heat at constant pressure \eqn{c_p = 1004.6} J kg\eqn{^{-1}} K\eqn{^{-1}}.}
#'   \item{CV_DRY}{Specific heat at constant volume \eqn{c_v = c_p - R_d}.}
#'   \item{KAPPA}{Poisson exponent \eqn{\kappa = R_d / c_p}.}
#'   \item{GAMMA_DRY}{Heat capacity ratio \eqn{\gamma = c_p / c_v}.}
#'   \item{DEFAULT_HYDROSTATIC_SCALE_M}{Default hydrostatic half-wavelength cutoff (10000 m).}
#' }
#' @name nh2d_constants
#' @export
GRAVITY <- 9.80665

#' @rdname nh2d_constants
#' @export
R_DRY <- 287.04

#' @rdname nh2d_constants
#' @export
CP_DRY <- 1004.6

#' @rdname nh2d_constants
#' @export
CV_DRY <- CP_DRY - R_DRY

#' @rdname nh2d_constants
#' @export
KAPPA <- R_DRY / CP_DRY

#' @rdname nh2d_constants
#' @export
GAMMA_DRY <- CP_DRY / CV_DRY

#' @rdname nh2d_constants
#' @export
DEFAULT_HYDROSTATIC_SCALE_M <- 10000.0

#' @rdname nh2d_constants
#' @export
nh2d_constants <- list(
  GRAVITY = GRAVITY,
  R_DRY = R_DRY,
  CP_DRY = CP_DRY,
  CV_DRY = CV_DRY,
  KAPPA = KAPPA,
  GAMMA_DRY = GAMMA_DRY,
  DEFAULT_HYDROSTATIC_SCALE_M = DEFAULT_HYDROSTATIC_SCALE_M
)

#' Double-Precision Torch Tensor Helpers
#'
#' Utility constructors ensuring explicit 64-bit (`torch_float64()`) precision
#' without modifying the user's global `torch` default dtype.
#'
#' @param x Numeric R vector/matrix/array or `torch_tensor`.
#' @param requires_grad Logical; mark newly created tensor for autograd.
#' @param ... Integer dimensions passed to `f64_zeros()`.
#' @param dims Integer vector of tensor dimensions.
#' @param value Numeric scalar value.
#' @return A `torch_dtype` (`nh2d_dtype()`) or float64 `torch_tensor`.
#' @name f64_helpers
#' @export
nh2d_dtype <- function() {
  torch_float64()
}

#' @rdname f64_helpers
#' @export
as_f64_tensor <- function(x, requires_grad = FALSE) {
  if (inherits(x, "torch_tensor")) {
    if (x$dtype != torch_float64()) {
      x <- x$to(dtype = torch_float64())
    }
    if (requires_grad && !x$requires_grad) {
      x <- x$detach()$requires_grad_(TRUE)
    }
    return(x)
  }
  torch_tensor(x, dtype = torch_float64(), requires_grad = requires_grad)
}

#' @rdname f64_helpers
#' @export
f64_zeros <- function(...) {
  torch_zeros(c(...), dtype = torch_float64())
}

#' @rdname f64_helpers
#' @export
f64_full <- function(dims, value) {
  torch_full(dims, as.numeric(value), dtype = torch_float64())
}

#' @rdname f64_helpers
#' @export
f64_scalar <- function(value) {
  torch_scalar_tensor(as.numeric(value), dtype = torch_float64())
}
