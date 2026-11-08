#' Predict y with VAEReg
#'
#' Deterministic: the prediction is computed from the latent mean, so
#' repeated calls on the same data return identical values. New data are
#' scaled with the training statistics stored by \code{vae_fit()}, and results
#' are in the original units of \code{y}.
#'
#' @param model Fitted Python VAEReg.
#' @param X Numeric matrix or data frame with the same columns as the training
#'   data (finite values only), or a numeric vector for a single sample. If
#'   both have column names, the columns are matched by name.
#' @return Numeric vector of predicted values.
#' @examples
#' if (vae_available()) {
#'   X <- matrix(rnorm(2000), nrow = 200, ncol = 10)
#'   y <- X[, 1] - X[, 2] + rnorm(200, sd = 0.1)
#'   model <- vae_build(input_dim = ncol(X), hidden_enc = 32L, hidden_dec = 32L,
#'                      latent_dim = 4L, seed = 1L)
#'   vae_fit(model, X, y, epochs = 30L)
#'   head(vae_predict(model, X))
#' }
#' @export
vae_predict <- function(model, X) {
  .check_model(model); .assert_fitted(model)
  X <- .check_x(model, X)
  as.numeric(reticulate::py_to_r(model$predict(X, verbose = 0L)))
}

#' Extract latent embeddings from VAEReg
#'
#' Returns the latent mean of each sample (deterministic).
#'
#' @param model Fitted Python VAEReg.
#' @param X Numeric matrix or data frame with the same columns as the training
#'   data, or a numeric vector for a single sample.
#' @return Matrix of latent embeddings (samples x latent_dim).
#' @examples
#' if (vae_available()) {
#'   X <- matrix(rnorm(2000), nrow = 200, ncol = 10)
#'   model <- vae_build(input_dim = ncol(X), hidden_enc = 32L, hidden_dec = 32L,
#'                      latent_dim = 4L, seed = 1L)
#'   vae_fit(model, X, X[, 1], epochs = 20L)
#'   dim(vae_encode(model, X))
#' }
#' @export
vae_encode <- function(model, X) {
  .check_model(model); .assert_fitted(model)
  X <- .check_x(model, X)
  enc <- model$encode(X, training = FALSE)
  reticulate::py_to_r(reticulate::py_get_item(enc, 0L)$numpy())
}

#' Save and load a fitted VAEReg
#'
#' Saves the architecture, the weights, the predictor and target scaling and
#' the column names in a single Keras file, so the loaded model predicts
#' exactly like the saved one. The training history is not saved.
#'
#' @param model Fitted Python VAEReg.
#' @param file Path of a \code{.keras} file.
#' @return \code{vae_save()} returns \code{file} invisibly; \code{vae_load()}
#'   returns the model.
#' @examples
#' if (vae_available()) {
#'   X <- matrix(rnorm(2000), nrow = 200, ncol = 10)
#'   model <- vae_build(input_dim = ncol(X), hidden_enc = 32L, hidden_dec = 32L,
#'                      latent_dim = 4L, seed = 1L)
#'   vae_fit(model, X, X[, 1], epochs = 20L)
#'   f <- tempfile(fileext = ".keras")
#'   vae_save(model, f)
#'   model2 <- vae_load(f)
#'   all.equal(vae_predict(model2, X), vae_predict(model, X))
#' }
#' @export
vae_save <- function(model, file) {
  .check_model(model)
  if (!is.character(file) || length(file) != 1L || !grepl("\\.keras$", file))
    stop("file must be a single path ending in .keras", call. = FALSE)
  if (!.is_fitted(model)) warning("Saving a model that has not been fitted.", call. = FALSE)
  model$save(normalizePath(file, mustWork = FALSE))
  invisible(file)
}

#' @rdname vae_save
#' @export
vae_load <- function(file) {
  .soilvae_assert_tf()
  vae_py_module()          # registers VAEReg with Keras
  .keras()$saving$load_model(normalizePath(file, mustWork = TRUE))
}
