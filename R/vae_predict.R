#' Predict y using VAEReg (via latent z -> y_head)
#'
#' @param model Python VAEReg
#' @param X matrix
#' @return Numeric vector of predicted values.
#' @examples
#' \dontrun{
#'   vae_configure()
#'   X <- matrix(rnorm(200), nrow = 20, ncol = 10)
#'   y <- rnorm(20)
#'   model <- vae_build(input_dim = ncol(X))
#'   vae_fit(model, X, y, epochs = 5L)
#'   preds <- vae_predict(model, X)
#' }
#' @export
vae_predict <- function(model, X) {
  X <- as.matrix(X)
  z <- model$encode(X, training = FALSE)[[1]]
  as.numeric(model$y_head(z, training = FALSE)$numpy())
}

#' Extract latent embeddings (z) from VAEReg
#'
#' @param model Python VAEReg
#' @param X matrix
#' @return Matrix of latent embeddings (samples x latent_dim).
#' @examples
#' \dontrun{
#'   vae_configure()
#'   X <- matrix(rnorm(200), nrow = 20, ncol = 10)
#'   y <- rnorm(20)
#'   model <- vae_build(input_dim = ncol(X))
#'   vae_fit(model, X, y, epochs = 5L)
#'   z <- vae_encode(model, X)
#' }
#' @export
vae_encode <- function(model, X) {
  X <- as.matrix(X)
  z <- model$encode(X, training = FALSE)[[1]]
  z$numpy()
}
