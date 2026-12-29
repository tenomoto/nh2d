# Physical constants and FP64 tensor helpers for nh2d
# SI units matching JAFES (Enomoto et al. 2008; Juang 2000)

GRAVITY <- 9.80665              # Gravitational acceleration g [m s^-2]
R_DRY <- 287.04                 # Gas constant for dry air R_d [J kg^-1 K^-1]
CP_DRY <- 1004.6                # Specific heat at constant pressure c_p [J kg^-1 K^-1]
CV_DRY <- CP_DRY - R_DRY        # Specific heat at constant volume c_v [J kg^-1 K^-1]
KAPPA <- R_DRY / CP_DRY         # R_d / c_p
GAMMA_DRY <- CP_DRY / CV_DRY    # c_p / c_v

# Default hydrostatic horizontal half-wavelength scale [m] (~20 km full wavelength)
# following Juang (2000) and Enomoto & Juang (2012)
DEFAULT_HYDROSTATIC_SCALE_M <- 10000.0

#' Return default double-precision torch dtype
#' @return torch_float64()
nh2d_dtype <- function() {
  torch::torch_float64()
}

#' Convert a numeric vector/matrix/array or torch_tensor to a float64 torch_tensor
#'
#' Preserves autograd history if `x` is already a float64 `torch_tensor`.
#'
#' @param x Numeric R object or `torch_tensor`.
#' @param requires_grad Logical; whether to mark a newly created tensor for autograd.
#' @return A `torch_tensor` with dtype `torch_float64()`.
as_f64_tensor <- function(x, requires_grad = FALSE) {
  if (inherits(x, "torch_tensor")) {
    if (x$dtype != torch::torch_float64()) {
      x <- x$to(dtype = torch::torch_float64())
    }
    if (requires_grad && !x$requires_grad) {
      x <- x$detach()$requires_grad_(TRUE)
    }
    return(x)
  }
  torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = requires_grad)
}
