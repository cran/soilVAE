#' Fit VAEReg
#'
#' Standardises \code{y} and, by default, \code{X} with training statistics.
#' Both are stored in the model, so \code{vae_predict()} scales new data the
#' same way and returns the original units of \code{y}.
#'
#' With validation data (\code{X_val}/\code{y_val}, or a share of the training
#' rows via \code{validation_split}), training stops when the validation
#' \emph{prediction} loss stops improving and the best weights are restored,
#' and the learning rate is halved when that loss stalls. Neither happens
#' during the first \code{patience} epochs (a warm-up), because early
#' validation losses are noisy.
#'
#' All inputs are checked before the model is changed. Calling
#' \code{vae_fit()} again on the same model continues training from the
#' current weights, with the scaling recomputed from the new data; build a new
#' model with \code{vae_build()} to start afresh.
#'
#' @param model Python VAEReg object from \code{vae_build()}.
#' @param X Numeric predictor matrix or data frame (n x p) of finite values.
#'   Its column names, if any, are stored and checked by \code{vae_predict()}.
#' @param y Numeric response (length n), finite values only.
#' @param X_val,y_val Optional validation predictors (same columns as
#'   \code{X}) and response. Give both or neither.
#' @param validation_split Share of the training rows held out for validation
#'   when \code{X_val} is not given (default 0: no validation, no early
#'   stopping). Rows are drawn with R's random number generator, so use
#'   \code{set.seed()} for a reproducible split.
#' @param scale_x How to scale the predictors (stored in the model and applied
#'   to new data automatically):
#'   \describe{
#'     \item{\code{"global"} (default, or \code{TRUE})}{centre each predictor
#'       and divide all of them by one overall SD. This keeps the relative
#'       size of the predictors, which suits spectra: noisy bands with little
#'       variance are not inflated.}
#'     \item{\code{"band"}}{centre and scale each predictor by its own SD, for
#'       predictors on unrelated scales.}
#'     \item{\code{"none"} (or \code{FALSE})}{no scaling, if you scale
#'       \code{X} yourself.}
#'   }
#' @param epochs Maximum number of epochs.
#' @param batch_size Mini-batch size.
#' @param patience Early-stopping patience in epochs (only with validation data).
#' @param verbose 0, 1 or 2, passed to Keras.
#' @param reduce_lr With validation data, halve the learning rate when the
#'   validation prediction loss stops improving (default \code{TRUE}).
#' @return The fitted model, invisibly (it is also updated in place). Use
#'   \code{vae_history()} for the per-epoch losses.
#' @examples
#' if (vae_available()) {
#'   X <- matrix(rnorm(2000), nrow = 200, ncol = 10)
#'   y <- X[, 1] - X[, 2] + rnorm(200, sd = 0.1)
#'   model <- vae_build(input_dim = ncol(X), hidden_enc = 32L, hidden_dec = 32L,
#'                      latent_dim = 4L, seed = 1L)
#'   vae_fit(model, X, y, validation_split = 0.2, epochs = 30L)
#' }
#' @export
vae_fit <- function(model, X, y,
                    X_val = NULL, y_val = NULL,
                    epochs = 80L, batch_size = 64L,
                    patience = 10L, verbose = 0L, reduce_lr = TRUE,
                    validation_split = 0, scale_x = c("global", "band", "none")) {
  .check_model(model)
  if (isTRUE(scale_x)) scale_x <- "global"
  if (isFALSE(scale_x)) scale_x <- "none"
  scale_x <- match.arg(scale_x)
  # ---- check every input before touching the model ----
  X <- .check_x(model, X)
  y <- .check_y(y, nrow(X))
  if (xor(is.null(X_val), is.null(y_val)))
    stop("Give both X_val and y_val, or neither.", call. = FALSE)
  has_val <- !is.null(X_val)
  if (has_val) {
    X_val <- .check_x(model, X_val, "X_val")
    y_val <- .check_y(y_val, nrow(X_val), "y_val")
  }
  if (!is.numeric(validation_split) || length(validation_split) != 1L ||
      !is.finite(validation_split) || validation_split < 0 || validation_split >= 1)
    stop("validation_split must be a number in [0, 1).", call. = FALSE)
  if (has_val && validation_split > 0)
    stop("Give X_val/y_val or validation_split, not both.", call. = FALSE)
  .check_count(epochs, "epochs"); .check_count(batch_size, "batch_size")
  .check_count(patience, "patience")
  if (!verbose %in% 0:2) stop("verbose must be 0, 1 or 2.", call. = FALSE)

  if (validation_split > 0) {
    n_va <- max(1L, round(validation_split * nrow(X)))
    if (nrow(X) - n_va < 2L)
      stop("Too few rows left for training after validation_split.", call. = FALSE)
    va <- sample.int(nrow(X), n_va)
    X_val <- X[va, , drop = FALSE]; y_val <- y[va]
    X <- X[-va, , drop = FALSE];    y <- y[-va]
    has_val <- TRUE
  }
  if (nrow(X) < 2L) stop("At least 2 training rows are needed.", call. = FALSE)

  # ---- store scaling and column names in the model ----
  if (!is.null(colnames(X)) && is.null(.feature_names(model)))
    model$set_feature_names(colnames(X))
  if (scale_x == "none") {
    model$set_input_scaling(NULL, NULL)
  } else {
    mx <- colMeans(X)
    sx <- if (scale_x == "band") apply(X, 2, stats::sd)
          else rep(sqrt(mean(sweep(X, 2, mx)^2)), ncol(X))
    model$set_input_scaling(unname(mx), unname(ifelse(is.finite(sx) & sx > 0, sx, 1)))
  }

  mu <- mean(y); s <- stats::sd(y); if (!is.finite(s) || s == 0) s <- 1
  model$set_target_scaling(mu, s)
  std <- function(v) matrix((v - mu) / s, ncol = 1)

  keras <- .keras()
  args <- list(x = X, y = std(y), epochs = as.integer(epochs),
               batch_size = as.integer(batch_size), verbose = as.integer(verbose))
  if (has_val) {
    args$validation_data <- reticulate::tuple(X_val, std(y_val))
    # Neither callback acts during a warm-up of `patience` epochs: early
    # validation losses are noisy, and a lucky early epoch must not end training.
    warm <- min(as.integer(patience), as.integer(epochs) %/% 2L)
    args$callbacks <- list(keras$callbacks$EarlyStopping(
      monitor = "val_y_loss", mode = "min", start_from_epoch = warm,
      patience = as.integer(patience), restore_best_weights = TRUE))
    if (isTRUE(reduce_lr))
      args$callbacks <- c(args$callbacks, vae_py_module()$ReduceLROnPlateauAfter(
        start_from_epoch = warm, monitor = "val_y_loss", mode = "min", factor = 0.5,
        patience = max(2L, as.integer(patience) %/% 3L), min_lr = 1e-6))
  }
  do.call(model$fit, args)
  model$mark_fitted()
  invisible(model)
}

#' Training history of a fitted VAEReg
#'
#' @param model Python VAEReg fitted with \code{vae_fit()}.
#' @return A list of per-epoch values of the last \code{vae_fit()} call:
#'   \code{loss}, \code{recon_loss}, \code{kl_loss}, \code{y_loss}, and with
#'   validation data the same names prefixed by \code{val_} (and the learning
#'   rate, \code{learning_rate}). \code{y_loss} is on the standardised scale of
#'   y. The history is kept only in the R session where the model was fitted;
#'   \code{vae_save()} does not store it.
#' @examples
#' if (vae_available()) {
#'   X <- matrix(rnorm(2000), nrow = 200, ncol = 10)
#'   model <- vae_build(input_dim = 10L, hidden_enc = 32L, hidden_dec = 32L,
#'                      latent_dim = 4L, seed = 1L)
#'   vae_fit(model, X, X[, 1], validation_split = 0.2, epochs = 20L)
#'   h <- vae_history(model)
#'   plot(h$val_y_loss, type = "l", xlab = "Epoch", ylab = "Validation y loss")
#' }
#' @export
vae_history <- function(model) {
  h <- tryCatch(model$history$history, error = function(e) NULL)
  if (is.null(h)) {
    if (.is_fitted(model))
      stop("No training history: it is not saved with the model, only kept in ",
           "the session where vae_fit() ran.", call. = FALSE)
    stop("The model has not been fitted yet.", call. = FALSE)
  }
  lapply(reticulate::py_to_r(h), unlist)
}
