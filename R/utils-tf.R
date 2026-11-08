#' Is the Python backend available?
#'
#' Checks that 'Python' with 'TensorFlow' and 'Keras' (version 3 or later,
#' running on the 'TensorFlow' backend) can be found by 'reticulate'. Use it to
#' guard code that builds or fits a model.
#'
#' The check never installs or downloads anything. If 'Python' is not yet
#' running in this R session, it first looks for an environment that has
#' 'TensorFlow' (the \code{"r-soilvae"} environment made by \code{vae_install()},
#' one chosen with \code{vae_configure()}, or the other places 'reticulate'
#' searches) and returns \code{FALSE} without starting 'Python' if there is none.
#'
#' @return \code{TRUE} or \code{FALSE}.
#' @seealso \code{vae_install()} to install the backend, \code{vae_configure()}
#'   to select a 'Python' environment.
#' @examples
#' vae_available()
#' @export
vae_available <- function() {
  # Stop reticulate from downloading a Python of its own while it searches.
  old <- Sys.getenv("RETICULATE_USE_MANAGED_VENV", unset = NA)
  Sys.setenv(RETICULATE_USE_MANAGED_VENV = "false")
  on.exit(if (is.na(old)) Sys.unsetenv("RETICULATE_USE_MANAGED_VENV")
          else Sys.setenv(RETICULATE_USE_MANAGED_VENV = old), add = TRUE)

  if (!reticulate::py_available(initialize = FALSE)) {
    cfg <- tryCatch(reticulate::py_discover_config("tensorflow"),
                    error = function(e) NULL)
    if (is.null(cfg) || is.null(cfg$required_module_path)) return(FALSE)
  }
  tryCatch({
    reticulate::py_module_available("tensorflow") &&
      reticulate::py_module_available("keras") && {
        keras <- reticulate::import("keras")
        utils::compareVersion(as.character(keras$`__version__`), "3.0.0") >= 0 &&
          identical(as.character(keras$backend$backend()), "tensorflow")
      }
  }, error = function(e) FALSE)
}

#' Internal check: stop with a helpful message when the backend is missing
#' @noRd
.soilvae_assert_tf <- function() {
  if (!isTRUE(vae_available())) {
    msg <- c("soilVAE needs Python with TensorFlow (>= 2.16) and Keras (>= 3).\n",
             "Install them once with vae_install().")
    if (reticulate::py_available(initialize = FALSE))
      msg <- c(msg, "\nPython is already running in this session (",
               reticulate::py_config()$python, ") and cannot be switched: ",
               "restart R, then call vae_configure() before any other soilVAE function.")
    stop(msg, call. = FALSE)
  }
  invisible(TRUE)
}

# Internal: coerce predictor data to a numeric matrix and check it against the
# model (number of columns, finite values, column names).
.check_x <- function(model, X, what = "X") {
  p <- as.integer(reticulate::py_to_r(model$input_dim))
  if (is.data.frame(X)) {
    if (!all(vapply(X, is.numeric, logical(1))))
      stop("All columns of ", what, " must be numeric.", call. = FALSE)
    X <- as.matrix(X)
  } else if (is.null(dim(X)) && is.numeric(X) && length(X) == p) {
    X <- matrix(X, nrow = 1L, dimnames = list(NULL, names(X)))   # one sample
  }
  X <- as.matrix(X)
  if (!is.numeric(X)) stop(what, " must be a numeric matrix.", call. = FALSE)
  if (nrow(X) < 1L) stop(what, " has no rows.", call. = FALSE)
  if (ncol(X) != p)
    stop(sprintf("%s has %d columns but the model was built for %d.", what, ncol(X), p),
         call. = FALSE)
  if (!all(is.finite(X)))
    stop(what, " must contain only finite values (no NA, NaN or Inf).", call. = FALSE)

  ref <- .feature_names(model)
  cn <- colnames(X)
  if (!is.null(ref) && !is.null(cn) && !identical(cn, ref)) {
    if (setequal(cn, ref) && !anyDuplicated(cn)) {
      X <- X[, ref, drop = FALSE]                       # same columns, new order
    } else {
      stop("The column names of ", what, " do not match those used to fit the model.",
           call. = FALSE)
    }
  }
  storage.mode(X) <- "double"
  X
}

# Internal: check a response vector.
.check_y <- function(y, n, what = "y") {
  if (is.factor(y) || !is.numeric(y))
    stop(what, " must be numeric.", call. = FALSE)
  y <- as.numeric(y)
  if (length(y) != n)
    stop(sprintf("%s has length %d but there are %d rows of predictors.", what, length(y), n),
         call. = FALSE)
  if (!all(is.finite(y)))
    stop(what, " must contain only finite values (no NA, NaN or Inf).", call. = FALSE)
  y
}

.feature_names <- function(model) {
  fn <- tryCatch(reticulate::py_to_r(model$feature_names), error = function(e) NULL)
  if (is.null(fn)) NULL else as.character(unlist(fn))
}

.is_fitted <- function(model) {
  isTRUE(tryCatch(reticulate::py_to_r(model$is_fitted()), error = function(e) FALSE))
}

.assert_fitted <- function(model) {
  if (!.is_fitted(model))
    stop("The model has not been fitted yet: call vae_fit() first.", call. = FALSE)
  invisible(TRUE)
}

# Internal: argument checks
.check_model <- function(model) {
  ok <- inherits(model, "python.builtin.object") &&
    isTRUE(tryCatch(reticulate::py_has_attr(model, "set_target_scaling"),
                    error = function(e) FALSE))
  if (!ok) stop("model must be a VAEReg model from vae_build() or vae_load().", call. = FALSE)
  invisible(TRUE)
}

.check_count <- function(x, what, scalar = TRUE) {
  ok <- is.numeric(x) && length(x) >= 1L && all(is.finite(x)) &&
    all(x >= 1) && all(x == round(x)) && (!scalar || length(x) == 1L)
  if (!ok) stop(what, if (scalar) " must be a positive whole number."
                else " must be a vector of positive whole numbers.", call. = FALSE)
  invisible(TRUE)
}

.check_num <- function(x, what, lo = -Inf, hi = Inf, lo_open = FALSE, hi_open = FALSE) {
  ok <- is.numeric(x) && length(x) == 1L && is.finite(x) &&
    (if (lo_open) x > lo else x >= lo) && (if (hi_open) x < hi else x <= hi)
  if (!ok) {
    rng <- if (is.finite(lo) || is.finite(hi))
      sprintf(" in %s%s, %s%s", if (lo_open) "(" else "[", lo, hi, if (hi_open) ")" else "]")
    else ""
    stop(what, " must be a single number", rng, ".", call. = FALSE)
  }
  invisible(TRUE)
}
