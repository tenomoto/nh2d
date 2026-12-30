# Automatic differentiation utilities for nh2d (torch for R):
# - JVP helper using Townsend's (2017) double-backward trick via autograd_grad
# - VJP helper using reverse-mode autograd_grad
# - State inner product, norm, and linear-algebra helpers
# - Discrete adjoint identity test and Taylor convergence test drivers

#' Check whether an autograd_grad return slot is a defined torch_tensor
is_defined_tensor <- function(z) {
  !is.null(z) && inherits(z, "torch_tensor") && !is_undefined_tensor(z)
}

#' Flatten a single torch_tensor or (named) list of torch_tensors + container metadata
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

#' Reconstruct a single tensor or classed/named list from a flat list of tensors
unflatten_tensors <- function(flat_list, meta) {
  if (meta$is_single) return(flat_list[[1L]])
  out <- flat_list
  if (!is.null(meta$names)) names(out) <- meta$names
  if (!is.null(meta$cls) && !identical(meta$cls, "list")) class(out) <- meta$cls
  out
}

#' Compute a Jacobian-Vector Product (JVP) using the double-backward trick
#'
#' Implements Townsend (2017)'s double-backward trick using `autograd_grad`:
#' Given `f: x -> y`, primal `primals` (`x`), and tangent `tangents` (`v`),
#' evaluates `y = f(x)` and `dy = (df/dx) v` in two reverse-mode passes:
#'   1. `g(u) = autograd_grad(y, x, grad_outputs = u, create_graph = TRUE)` for dummy `u`
#'   2. `dy   = autograd_grad(g, u, grad_outputs = v)`
#'
#' Supports both single `torch_tensor` and (named) lists of `torch_tensor`s
#' (such as `nh2d_state`) for inputs and outputs.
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

  # Dummy cotangent tensors u with requires_grad = TRUE
  u_active <- lapply(y_list[active_out], function(z) torch_zeros_like(z, requires_grad = TRUE))

  # Pass 1: g(u) = (dy/dx)^T u with create_graph = TRUE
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
    # Pass 2: d/du <g(u), v> = (dy/dx) v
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

#' Compute a Vector-Jacobian Product (VJP / Adjoint) using reverse-mode autograd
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

#' Euclidean inner product <a, b> across two tensors or matching lists of tensors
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

#' Euclidean L2 norm ||a||_2 across a tensor or list of tensors
state_norm <- function(a) {
  sqrt(state_dot(a, a))
}

#' Scale a tensor or list of tensors by scalar `alpha` (detached)
state_scale <- function(a, alpha) {
  am <- flatten_tensors(a)
  s <- as.numeric(alpha)
  unflatten_tensors(lapply(am$tensors, function(x) x$detach() * s), am)
}

#' Linear combination a + alpha * b across tensors or matching lists of tensors (detached)
state_axpy <- function(a, b, alpha = 1.0) {
  am <- flatten_tensors(a)
  bm <- flatten_tensors(b)
  s <- as.numeric(alpha)
  out <- Map(function(x, y) x$detach() + y$detach() * s, am$tensors, bm$tensors)
  unflatten_tensors(out, am)
}

#' Subtract two matching tensors or state lists: a - b (detached)
state_sub <- function(a, b) {
  state_axpy(a, b, alpha = -1.0)
}

#' Create a Gaussian float64 perturbation matching a state structure (optionally sanitized for grid)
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

#' Conduct the discrete adjoint identity test: <M dx, y_hat> == <dx, M^T y_hat>
#'
#' Uses `jvp_double_backward` for the tangent linear model `M dx` and `vjp_reverse`
#' for the adjoint model `M^T y_hat`.
adjoint_test <- function(f, primals, tangents, cotangents) {
  jvp_res <- jvp_double_backward(f, primals, tangents)
  vjp_res <- vjp_reverse(f, primals, cotangents)

  lhs <- state_dot(jvp_res$tangents_out, cotangents)
  rhs <- state_dot(tangents, vjp_res$cotangents_out)
  abs_err <- abs(lhs - rhs)
  rel_err <- abs_err / max(abs(lhs), abs(rhs), 1e-30)

  list(lhs = lhs, rhs = rhs, abs_err = abs_err, rel_err = rel_err)
}

#' Conduct Taylor convergence tests for both the TLM (JVP) and scalar Adjoint gradient
#'
#' Evaluates across decreasing step sizes `epsilons`:
#' 1. Forward JVP relative error:  `||f(x + eps dx) - f(x) - eps M dx|| / ||eps M dx|| = O(eps)`
#' 2. Centered JVP relative error: `||(f(x + eps dx) - f(x - eps dx)) / (2 eps) - M dx|| / ||M dx|| = O(eps^2)`
#' 3. Scalar cost `J(x) = 0.5 * ||f(x)||^2` gradient Taylor ratio `R1(eps) -> 1` (`|1 - R1| = O(eps)`)
#'    and quadratic remainder `|J(x + eps dx) - J(x) - eps <grad J, dx>| = O(eps^2)`.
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
