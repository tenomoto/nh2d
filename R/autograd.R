# Automatic differentiation utilities for nh2d (torch for R):
# - JVP helper using Townsend's (2017) double-backward trick via autograd_grad
# - VJP helper using reverse-mode autograd_grad
# - State inner product, norm, and linear-algebra helpers
# - Discrete adjoint identity test and Taylor convergence test drivers

# Internal: check whether an autograd_grad return slot is a defined torch_tensor
is_defined_tensor <- function(z) {
  !is.null(z) && inherits(z, "torch_tensor") && !is_undefined_tensor(z)
}

# Internal: flatten a single torch_tensor or list of torch_tensors + container metadata
flatten_tensors <- function(obj) {
  if (inherits(obj, "torch_tensor")) {
    return(list(tensors = list(obj), is_single = TRUE, names = NULL, cls = NULL))
  }
  if (is.list(obj)) {
    if (!all(vapply(obj, inherits, logical(1), "torch_tensor"))) {
      stop("All elements of tensor container must be torch_tensor objects.")
    }
    return(list(
      tensors = unname(obj),
      is_single = FALSE,
      names = names(obj),
      cls = class(obj)
    ))
  }
  stop("Expected a torch_tensor or list of torch_tensors.")
}

# Internal: reconstruct a single tensor or classed/named list from a flat tensor list
unflatten_tensors <- function(flat_list, meta) {
  if (meta$is_single) return(flat_list[[1L]])
  out <- flat_list
  if (!is.null(meta$names)) names(out) <- meta$names
  if (!is.null(meta$cls) && !identical(meta$cls, "list")) class(out) <- meta$cls
  out
}

#' Jacobian-Vector (JVP) and Vector-Jacobian (VJP) Products
#'
#' `jvp_double_backward()` computes a forward-mode Jacobian-Vector Product
#' \eqn{(df/dx)\,v} via Townsend's (2017) double-backward trick using only
#' `torch::autograd_grad()`. `vjp_reverse()` computes the reverse-mode
#' Vector-Jacobian Product (adjoint) \eqn{(df/dx)^T \hat{y}}. Both accept
#' single `torch_tensor` objects or lists of tensors such as `nh2d_state`.
#'
#' @param f Differentiable function mapping `primals` to a `torch_tensor` or list of tensors.
#' @param primals Primal input `torch_tensor` or list of tensors.
#' @param tangents Tangent perturbation matching `primals` (for JVP).
#' @param cotangents Cotangent vector matching `f(primals)` (for VJP).
#' @param create_graph Logical; if `TRUE`, retain graph for higher-order differentiation.
#' @return A named list `(primals_out, tangents_out)` for JVP or
#'   `(primals_out, cotangents_out)` for VJP.
#' @name nh2d_ad
#' @export
jvp_double_backward <- function(f, primals, tangents, create_graph = FALSE) {
  p_meta <- flatten_tensors(primals)
  t_meta <- flatten_tensors(tangents)
  if (length(p_meta$tensors) != length(t_meta$tensors)) {
    stop("primals and tangents must have the same number of tensors.")
  }

  p_in <- lapply(p_meta$tensors, function(z) {
    if (create_graph && z$requires_grad) z else z$detach()$requires_grad_(TRUE)
  })
  t_in <- lapply(t_meta$tensors, function(z) {
    if (create_graph) z else z$detach()
  })

  y_raw <- f(unflatten_tensors(p_in, p_meta))
  y_meta <- flatten_tensors(y_raw)
  y_list <- y_meta$tensors

  active_out <- which(vapply(y_list, function(z) isTRUE(z$requires_grad), logical(1)))
  jvp_full <- lapply(y_list, torch_zeros_like)
  if (length(active_out) == 0L) {
    return(list(primals_out = y_raw, tangents_out = unflatten_tensors(jvp_full, y_meta)))
  }

  u_active <- lapply(y_list[active_out], function(z) torch_zeros_like(z, requires_grad = TRUE))

  g_list <- autograd_grad(
    outputs = y_list[active_out],
    inputs = p_in,
    grad_outputs = u_active,
    create_graph = TRUE,
    retain_graph = TRUE,
    allow_unused = TRUE
  )

  active_g <- which(vapply(g_list, function(z) {
    is_defined_tensor(z) && isTRUE(z$requires_grad)
  }, logical(1)))

  if (length(active_g) > 0L) {
    jvp_active <- autograd_grad(
      outputs = g_list[active_g],
      inputs = u_active,
      grad_outputs = t_in[active_g],
      create_graph = create_graph,
      allow_unused = TRUE
    )
    for (idx in seq_along(active_out)) {
      if (is_defined_tensor(jvp_active[[idx]])) {
        jvp_full[[active_out[idx]]] <- jvp_active[[idx]]
      }
    }
  }

  list(
    primals_out = y_raw,
    tangents_out = unflatten_tensors(jvp_full, y_meta)
  )
}

#' @rdname nh2d_ad
#' @export
vjp_reverse <- function(f, primals, cotangents, create_graph = FALSE) {
  p_meta <- flatten_tensors(primals)
  p_in <- lapply(p_meta$tensors, function(z) {
    if (create_graph && z$requires_grad) z else z$detach()$requires_grad_(TRUE)
  })

  y_raw <- f(unflatten_tensors(p_in, p_meta))
  y_meta <- flatten_tensors(y_raw)
  c_meta <- flatten_tensors(cotangents)
  if (length(y_meta$tensors) != length(c_meta$tensors)) {
    stop("cotangents must have the same number of tensors as f(primals).")
  }

  active_out <- which(vapply(y_meta$tensors, function(z) isTRUE(z$requires_grad), logical(1)))
  vjp_full <- lapply(p_in, torch_zeros_like)
  if (length(active_out) > 0L) {
    c_in <- lapply(c_meta$tensors[active_out], function(z) if (create_graph) z else z$detach())
    grads <- autograd_grad(
      outputs = y_meta$tensors[active_out],
      inputs = p_in,
      grad_outputs = c_in,
      create_graph = create_graph,
      allow_unused = TRUE
    )
    for (i in seq_along(p_in)) {
      if (is_defined_tensor(grads[[i]])) vjp_full[[i]] <- grads[[i]]
    }
  }

  list(
    primals_out = y_raw,
    cotangents_out = unflatten_tensors(vjp_full, p_meta)
  )
}

#' State Vector Algebra Helpers
#'
#' Inner product, Euclidean norm, scaling, linear combinations, subtraction,
#' and Gaussian random perturbations on single tensors or `nh2d_state` objects.
#'
#' @param a,b,state A `torch_tensor` or list of tensors (`nh2d_state`).
#' @param alpha Numeric scalar multiplier.
#' @param grid Optional `nh2d_grid` to zero structural boundary/zero modes in `state_randn_like()`.
#' @param scale Numeric standard deviation for `state_randn_like()`.
#' @return A numeric scalar (`state_dot`, `state_norm`) or tensor/state container.
#' @name state_algebra
#' @export
state_dot <- function(a, b) {
  am <- flatten_tensors(a)
  bm <- flatten_tensors(b)
  if (length(am$tensors) != length(bm$tensors)) {
    stop("state_dot: mismatched container lengths.")
  }
  sum(mapply(
    function(x, y) as.numeric((x$detach() * y$detach())$sum()),
    am$tensors, bm$tensors
  ))
}

#' @rdname state_algebra
#' @export
state_norm <- function(a) {
  sqrt(state_dot(a, a))
}

#' @rdname state_algebra
#' @export
state_scale <- function(a, alpha) {
  am <- flatten_tensors(a)
  s <- as.numeric(alpha)
  unflatten_tensors(lapply(am$tensors, function(x) x$detach() * s), am)
}

#' @rdname state_algebra
#' @export
state_axpy <- function(a, b, alpha = 1.0) {
  am <- flatten_tensors(a)
  bm <- flatten_tensors(b)
  s <- as.numeric(alpha)
  out <- Map(function(x, y) x$detach() + y$detach() * s, am$tensors, bm$tensors)
  unflatten_tensors(out, am)
}

#' @rdname state_algebra
#' @export
state_sub <- function(a, b) {
  state_axpy(a, b, alpha = -1.0)
}

#' @rdname state_algebra
#' @export
state_randn_like <- function(state, grid = NULL, scale = 1.0) {
  m <- flatten_tensors(state)
  s <- as.numeric(scale)
  out <- lapply(m$tensors, function(z) torch_randn(z$shape, dtype = torch_float64()) * s)
  res <- unflatten_tensors(out, m)
  if (!is.null(grid) && is.list(res)) {
    if ("delta_spec" %in% names(res)) {
      res$delta_spec <- res$delta_spec * grid$div_mask_row
    }
    if (grid$bc == "specified" && "u_mean" %in% names(res)) {
      res$u_mean <- torch_zeros_like(res$u_mean)
    }
  }
  res
}

#' Adjoint Identity and Taylor Convergence Verification Tests
#'
#' `adjoint_test()` verifies the discrete adjoint identity
#' \eqn{\langle M\,\delta x, \hat{y}\rangle = \langle \delta x, M^T \hat{y}\rangle}
#' using [jvp_double_backward()] and [vjp_reverse()]. `taylor_test()` evaluates
#' forward and centered JVP residuals and scalar gradient Taylor ratios across
#' decreasing perturbation step sizes `epsilons`.
#'
#' @param f Differentiable mapping `x -> y`.
#' @param primals Base input state `x`.
#' @param tangents Perturbation direction `dx`.
#' @param cotangents Output cotangent `y_hat` (for `adjoint_test()`).
#' @param epsilons Numeric vector of decreasing positive step sizes.
#' @return A named list `(lhs, rhs, abs_err, rel_err)` for `adjoint_test()`, or
#'   a `data.frame` of convergence metrics for `taylor_test()`.
#' @name ad_verification
#' @export
adjoint_test <- function(f, primals, tangents, cotangents) {
  jvp_res <- jvp_double_backward(f, primals, tangents)
  vjp_res <- vjp_reverse(f, primals, cotangents)

  lhs <- state_dot(jvp_res$tangents_out, cotangents)
  rhs <- state_dot(tangents, vjp_res$cotangents_out)
  abs_err <- abs(lhs - rhs)
  rel_err <- abs_err / max(abs(lhs), abs(rhs), 1e-30)

  list(lhs = lhs, rhs = rhs, abs_err = abs_err, rel_err = rel_err)
}

#' @rdname ad_verification
#' @export
taylor_test <- function(
  f,
  primals,
  tangents,
  epsilons = 10^seq(-1, -6, by = -1)
) {
  jvp_res <- jvp_double_backward(f, primals, tangents)
  y0 <- jvp_res$primals_out
  dy <- jvp_res$tangents_out
  dy_norm <- max(state_norm(dy), 1e-30)

  J_fn <- function(x) {
    ym <- flatten_tensors(f(x))
    acc <- f64_scalar(0.0)
    for (z in ym$tensors) {
      acc <- acc + (z * z)$sum() * 0.5
    }
    acc
  }
  vjp_J <- vjp_reverse(J_fn, primals, f64_scalar(1.0))
  J0 <- as.numeric(vjp_J$primals_out$detach())
  dJ_dir <- state_dot(vjp_J$cotangents_out, tangents)

  n_eps <- length(epsilons)
  fwd_jvp_err <- numeric(n_eps)
  ctr_jvp_err <- numeric(n_eps)
  ratio_J <- numeric(n_eps)
  one_minus_ratio <- numeric(n_eps)
  rem_J <- numeric(n_eps)

  with_no_grad({
    for (k in seq_len(n_eps)) {
      eps <- epsilons[k]
      yp <- f(state_axpy(primals, tangents, alpha = eps))
      ym <- f(state_axpy(primals, tangents, alpha = -eps))

      rem_fwd <- state_axpy(state_sub(yp, y0), dy, alpha = -eps)
      fwd_jvp_err[k] <- state_norm(rem_fwd) / (eps * dy_norm)

      fd_ctr <- state_scale(state_sub(yp, ym), 1 / (2 * eps))
      ctr_jvp_err[k] <- state_norm(state_sub(fd_ctr, dy)) / dy_norm

      Jp <- 0.5 * state_dot(yp, yp)
      ratio_J[k] <- (Jp - J0) / (eps * dJ_dir)
      one_minus_ratio[k] <- abs(1 - ratio_J[k])
      rem_J[k] <- abs(Jp - J0 - eps * dJ_dir)
    }
  })

  data.frame(
    eps = epsilons,
    jvp_fwd_rel_err = fwd_jvp_err,
    jvp_ctr_rel_err = ctr_jvp_err,
    grad_taylor_ratio = ratio_J,
    grad_one_minus_ratio = one_minus_ratio,
    grad_taylor_rem = rem_J
  )
}
