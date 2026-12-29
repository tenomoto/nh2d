# Automatic differentiation utilities for nh2d:
# - JVP helper using the double-backward trick via torch::autograd_grad
# - VJP helper using reverse-mode torch::autograd_grad
# - State inner product, norm, and perturbation algebra
# - Adjoint test and Taylor test drivers

#' Flatten a single tensor or (named) list of tensors into a flat list + metadata
flatten_tensors <- function(obj) {
  if (inherits(obj, "torch_tensor")) {
    return(list(tensors = list(obj), is_single = TRUE, names = NULL))
  }
  if (is.list(obj)) {
    is_t <- vapply(obj, function(z) inherits(z, "torch_tensor"), logical(1))
    if (!all(is_t)) {
      stop("All elements of tensor container must be torch_tensor objects.")
    }
    return(list(tensors = unname(obj), is_single = FALSE, names = names(obj)))
  }
  stop("Expected a torch_tensor or list of torch_tensors.")
}

#' Reconstruct a single tensor or named list from a flat list of tensors
unflatten_tensors <- function(flat_list, meta) {
  if (meta$is_single) {
    return(flat_list[[1L]])
  }
  out <- flat_list
  if (!is.null(meta$names)) {
    names(out) <- meta$names
  }
  out
}

#' Compute a Jacobian-Vector Product (JVP) using the double-backward trick
#'
#' Implements Townsend (2017)'s double-backward trick using `torch::autograd_grad`:
#' Given `f: x -> y`, primal point `primals` (`x`), and tangent vector `tangents` (`v`),
#' computes `y = f(x)` and `dy = (df/dx) v` using two reverse-mode passes:
#'   1. `g(u) = autograd_grad(y, x, grad_outputs = u, create_graph = TRUE)` for dummy `u`
#'   2. `dy   = autograd_grad(g, u, grad_outputs = v)`
#'
#' Supports both single `torch_tensor` and (named) lists of `torch_tensor`s
#' (such as `NHState`) for both inputs and outputs.
#'
#' @param f Differentiable function mapping `primals` to a `torch_tensor` or list of `torch_tensor`s.
#' @param primals Primal input `torch_tensor` or list of `torch_tensor`s.
#' @param tangents Tangent direction `torch_tensor` or list of `torch_tensor`s matching `primals`.
#' @param create_graph Logical; if `TRUE`, retain graph for higher-order differentiation.
#' @return Named list `(primals_out, tangents_out)`.
jvp_double_backward <- function(f, primals, tangents, create_graph = FALSE) {
  p_meta <- flatten_tensors(primals)
  t_meta <- flatten_tensors(tangents)
  if (length(p_meta$tensors) != length(t_meta$tensors)) {
    stop("primals and tangents must have the same number of tensors.")
  }

  p_in <- lapply(p_meta$tensors, function(z) {
    if (create_graph && z$requires_grad) {
      z
    } else {
      z$detach()$requires_grad_(TRUE)
    }
  })
  t_in <- lapply(t_meta$tensors, function(z) {
    if (create_graph) z else z$detach()
  })

  y_raw <- f(unflatten_tensors(p_in, p_meta))
  y_meta <- flatten_tensors(y_raw)
  y_list <- y_meta$tensors
  n_out <- length(y_list)

  # Identify output tensors connected to the autograd graph
  active_out <- which(vapply(y_list, function(z) isTRUE(z$requires_grad), logical(1)))
  if (length(active_out) == 0L) {
    zero_out <- lapply(y_list, torch::torch_zeros_like)
    return(list(
      primals_out = y_raw,
      tangents_out = unflatten_tensors(zero_out, y_meta)
    ))
  }

  # Dummy cotangent tensors u with requires_grad = TRUE
  u_active <- lapply(y_list[active_out], function(z) {
    torch::torch_zeros_like(z, requires_grad = TRUE)
  })

  # First backward pass: g(u) = (dy/dx)^T u with create_graph = TRUE
  g_list <- torch::autograd_grad(
    outputs = y_list[active_out],
    inputs = p_in,
    grad_outputs = u_active,
    create_graph = TRUE,
    retain_graph = TRUE,
    allow_unused = TRUE
  )

  # Keep only defined input gradients that depend on u (requires_grad == TRUE)
  active_g <- which(vapply(g_list, function(z) {
    !is.null(z) && inherits(z, "torch_tensor") &&
      !torch::is_undefined_tensor(z) && isTRUE(z$requires_grad)
  }, logical(1)))

  jvp_full <- lapply(y_list, torch::torch_zeros_like)
  if (length(active_g) > 0L) {
    # Second backward pass: d/du <g(u), v> = (dy/dx) v
    jvp_active <- torch::autograd_grad(
      outputs = g_list[active_g],
      inputs = u_active,
      grad_outputs = t_in[active_g],
      create_graph = create_graph,
      allow_unused = TRUE
    )
    for (idx in seq_along(active_out)) {
      val <- jvp_active[[idx]]
      if (!is.null(val) && inherits(val, "torch_tensor") && !torch::is_undefined_tensor(val)) {
        jvp_full[[active_out[idx]]] <- val
      }
    }
  }

  list(
    primals_out = y_raw,
    tangents_out = unflatten_tensors(jvp_full, y_meta)
  )
}

#' Compute a Vector-Jacobian Product (VJP / Adjoint) using reverse-mode autograd
#'
#' Given `f: x -> y`, primal `primals` (`x`), and cotangent `cotangents` (`y_bar`),
#' computes `y = f(x)` and `x_bar = (df/dx)^T y_bar`.
#'
#' @param f Differentiable function mapping `primals` to a `torch_tensor` or list of `torch_tensor`s.
#' @param primals Primal input `torch_tensor` or list of `torch_tensor`s.
#' @param cotangents Cotangent vector matching the output of `f`.
#' @param create_graph Logical; if `TRUE`, retain graph for higher-order differentiation.
#' @return Named list `(primals_out, cotangents_out)`.
vjp_reverse <- function(f, primals, cotangents, create_graph = FALSE) {
  p_meta <- flatten_tensors(primals)
  p_in <- lapply(p_meta$tensors, function(z) {
    if (create_graph && z$requires_grad) {
      z
    } else {
      z$detach()$requires_grad_(TRUE)
    }
  })

  y_raw <- f(unflatten_tensors(p_in, p_meta))
  y_meta <- flatten_tensors(y_raw)
  c_meta <- flatten_tensors(cotangents)
  if (length(y_meta$tensors) != length(c_meta$tensors)) {
    stop("cotangents must have the same number of tensors as f(primals).")
  }

  active_out <- which(vapply(y_meta$tensors, function(z) isTRUE(z$requires_grad), logical(1)))
  vjp_full <- lapply(p_in, torch::torch_zeros_like)
  if (length(active_out) > 0L) {
    c_in <- lapply(c_meta$tensors[active_out], function(z) {
      if (create_graph) z else z$detach()
    })
    grads <- torch::autograd_grad(
      outputs = y_meta$tensors[active_out],
      inputs = p_in,
      grad_outputs = c_in,
      create_graph = create_graph,
      allow_unused = TRUE
    )
    for (i in seq_along(p_in)) {
      val <- grads[[i]]
      if (!is.null(val) && inherits(val, "torch_tensor") && !torch::is_undefined_tensor(val)) {
        vjp_full[[i]] <- val
      }
    }
  }

  list(
    primals_out = y_raw,
    cotangents_out = unflatten_tensors(vjp_full, p_meta)
  )
}

#' Euclidean inner product <a, b> across two tensors or matching lists of tensors
state_dot <- function(a, b) {
  am <- flatten_tensors(a)
  bm <- flatten_tensors(b)
  if (length(am$tensors) != length(bm$tensors)) {
    stop("state_dot: mismatched container lengths.")
  }
  acc <- 0.0
  for (i in seq_along(am$tensors)) {
    acc <- acc + as.numeric((am$tensors[[i]]$detach() * bm$tensors[[i]]$detach())$sum())
  }
  acc
}

#' Euclidean L2 norm ||a||_2 across a tensor or list of tensors
state_norm <- function(a) {
  sqrt(state_dot(a, a))
}

#' Linear combination a + alpha * b across tensors or matching lists of tensors
state_axpy <- function(a, b, alpha = 1.0) {
  am <- flatten_tensors(a)
  bm <- flatten_tensors(b)
  out <- vector("list", length(am$tensors))
  for (i in seq_along(am$tensors)) {
    out[[i]] <- am$tensors[[i]]$detach() + bm$tensors[[i]]$detach() * as.numeric(alpha)
  }
  unflatten_tensors(out, am)
}

#' Create a random float64 perturbation matching a state structure (optionally sanitized for grid)
state_randn_like <- function(state, grid = NULL, scale = 1.0) {
  m <- flatten_tensors(state)
  out <- lapply(m$tensors, function(z) {
    torch::torch_randn(z$shape, dtype = torch::torch_float64()) * as.numeric(scale)
  })
  res <- unflatten_tensors(out, m)
  if (!is.null(grid) && is.list(res)) {
    if ("delta_spec" %in% names(res)) {
      res$delta_spec <- res$delta_spec * grid$div_mask$unsqueeze(1L)
    }
    if (grid$bc == "specified" && "u_mean" %in% names(res)) {
      res$u_mean <- torch::torch_zeros_like(res$u_mean)
    }
  }
  res
}

#' Conduct the discrete adjoint identity test: <M dx, y_hat> == <dx, M^T y_hat>
#'
#' Uses `jvp_double_backward` for the tangent linear model `M dx` and `vjp_reverse`
#' for the adjoint model `M^T y_hat`.
#'
#' @param f Differentiable mapping `x -> y`.
#' @param primals Base state `x`.
#' @param tangents Input perturbation `dx`.
#' @param cotangents Output perturbation `y_hat`.
#' @return Named list `(lhs, rhs, abs_err, rel_err)`.
adjoint_test <- function(f, primals, tangents, cotangents) {
  jvp_res <- jvp_double_backward(f, primals, tangents)
  vjp_res <- vjp_reverse(f, primals, cotangents)

  lhs <- state_dot(jvp_res$tangents_out, cotangents)
  rhs <- state_dot(tangents, vjp_res$cotangents_out)
  abs_err <- abs(lhs - rhs)
  denom <- max(abs(lhs), abs(rhs), 1e-30)
  rel_err <- abs_err / denom

  list(
    lhs = lhs,
    rhs = rhs,
    abs_err = abs_err,
    rel_err = rel_err
  )
}

#' Conduct Taylor tests for both the TLM (JVP) and scalar Adjoint gradient
#'
#' Evaluates:
#' 1. Vector TLM Taylor test for `f(x + eps * dx)`:
#'    - Forward difference error: `||f(x + eps dx) - f(x) - eps M dx|| / ||eps M dx|| = O(eps)`
#'    - Centered difference error: `||(f(x + eps dx) - f(x - eps dx))/(2 eps) - M dx|| / ||M dx|| = O(eps^2)`
#' 2. Scalar cost function Taylor test for `J(x) = 0.5 * ||f(x)||^2`:
#'    - Ratio `R1(eps) = (J(x + eps dx) - J(x)) / (eps * <grad J, dx>) -> 1` with `|1 - R1| = O(eps)`
#'    - Quadratic remainder `|J(x + eps dx) - J(x) - eps * <grad J, dx>| = O(eps^2)`
#'
#' @param f Differentiable mapping `x -> y`.
#' @param primals Base state `x`.
#' @param tangents Perturbation direction `dx`.
#' @param epsilons Decreasing positive step sizes.
#' @return A `data.frame` with Taylor test metrics for each epsilon.
taylor_test <- function(
  f,
  primals,
  tangents,
  epsilons = 10^seq(-1, -6, by = -1)
) {
  # Exact JVP via double-backward trick
  jvp_res <- jvp_double_backward(f, primals, tangents)
  y0 <- jvp_res$primals_out
  dy <- jvp_res$tangents_out
  dy_norm <- max(state_norm(dy), 1e-30)

  # Exact scalar gradient via reverse-mode AD for J(x) = 0.5 * ||f(x)||^2
  J_fn <- function(x) {
    y <- f(x)
    ym <- flatten_tensors(y)
    acc <- torch::torch_scalar_tensor(0.0, dtype = torch::torch_float64())
    for (z in ym$tensors) {
      acc <- acc + (z * z)$sum() * 0.5
    }
    acc
  }
  vjp_J <- vjp_reverse(J_fn, primals, torch::torch_tensor(1.0, dtype = torch::torch_float64()))
  J0 <- as.numeric(vjp_J$primals_out$detach())
  dJ_dir <- state_dot(vjp_J$cotangents_out, tangents)

  n_eps <- length(epsilons)
  fwd_jvp_err <- numeric(n_eps)
  ctr_jvp_err <- numeric(n_eps)
  ratio_J <- numeric(n_eps)
  one_minus_ratio <- numeric(n_eps)
  rem_J <- numeric(n_eps)

  torch::with_no_grad({
    for (k in seq_len(n_eps)) {
      eps <- epsilons[k]
      xp <- state_axpy(primals, tangents, alpha = eps)
      xm <- state_axpy(primals, tangents, alpha = -eps)
      yp <- f(xp)
      ym <- f(xm)

      # Forward difference vs JVP
      diff_fwd <- state_axpy(yp, y0, alpha = -1.0)
      rem_vec <- state_axpy(diff_fwd, dy, alpha = -eps)
      fwd_jvp_err[k] <- state_norm(rem_vec) / (eps * dy_norm)

      # Centered difference vs JVP
      diff_ctr <- state_axpy(yp, ym, alpha = -1.0)
      fd_ctr <- state_axpy(state_axpy(dy, dy, alpha = -1.0), diff_ctr, alpha = 1.0 / (2.0 * eps))
      ctr_jvp_err[k] <- state_norm(state_axpy(fd_ctr, dy, alpha = -1.0)) / dy_norm

      # Scalar cost function Taylor test
      Jp <- 0.5 * state_dot(yp, yp)
      ratio_J[k] <- (Jp - J0) / (eps * dJ_dir)
      one_minus_ratio[k] <- abs(1.0 - ratio_J[k])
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
