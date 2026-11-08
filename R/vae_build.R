#' Build a supervised VAE regression model (VAEReg)
#'
#' The model encodes \code{x} into a Gaussian latent space, reconstructs
#' \code{x} from a latent sample, and predicts \code{y} from the latent mean.
#' It minimises
#' \deqn{\mathrm{MSE}(x, \hat x) + \beta\,\mathrm{KL} + \alpha\,\mathrm{MSE}(y_s, \hat y_s)}
#' where the reconstruction error is averaged over features and \eqn{y_s} is
#' \code{y} standardised by \code{vae_fit()}, so the three terms are on
#' comparable scales whatever the number of predictors or the units of
#' \code{y}.
#'
#' By default \code{vae_fit()} also centres and scales the predictors and stores
#' the scaling in the model, so raw (but preprocessed, e.g. SNV) spectra can be
#' passed to both \code{vae_fit()} and \code{vae_predict()}.
#'
#' @param input_dim Number of predictors (columns of \code{X}).
#' @param hidden_enc Integer vector of encoder layer sizes (one or more).
#' @param hidden_dec Integer vector of decoder layer sizes (one or more).
#' @param latent_dim Latent dimension.
#' @param dropout Dropout rate after each hidden layer, in [0, 1) (0 for none).
#' @param lr Adam learning rate (default \code{5e-4}).
#' @param beta_kl Weight of the KL term (default \code{1e-3}; 0 turns the
#'   model into a plain supervised autoencoder).
#' @param alpha_y Weight of the regression term (default 1).
#' @param l2 L2 penalty on the weights of the hidden layers (default
#'   \code{1e-4}; 0 for none).
#' @param seed Optional integer seed for weight initialisation and latent
#'   sampling (seeds Python, NumPy and TensorFlow). Use it for reproducible fits.
#' @return A compiled 'Python' 'Keras' model object (VAEReg), not yet fitted.
#' @references Kingma, D. P. and Welling, M. (2014). Auto-encoding variational
#'   Bayes. \doi{10.48550/arXiv.1312.6114}
#' @examples
#' if (vae_available()) {
#'   model <- vae_build(input_dim = 100L, seed = 1L)
#'   model$count_params()
#' }
#' @export
vae_build <- function(input_dim,
                      hidden_enc = c(512L, 256L),
                      hidden_dec = c(256L, 512L),
                      latent_dim = 32L,
                      dropout = 0.1,
                      lr = 5e-4,
                      beta_kl = 1e-3,
                      alpha_y = 1.0,
                      l2 = 1e-4,
                      seed = NULL) {
  .check_count(input_dim, "input_dim")
  .check_count(hidden_enc, "hidden_enc", scalar = FALSE)
  .check_count(hidden_dec, "hidden_dec", scalar = FALSE)
  .check_count(latent_dim, "latent_dim")
  .check_num(dropout, "dropout", lo = 0, hi = 1, hi_open = TRUE)
  .check_num(lr, "lr", lo = 0, lo_open = TRUE)
  .check_num(beta_kl, "beta_kl", lo = 0)
  .check_num(alpha_y, "alpha_y", lo = 0, lo_open = TRUE)
  .check_num(l2, "l2", lo = 0)
  if (!is.null(seed)) .check_num(seed, "seed")
  .soilvae_assert_tf()
  mod   <- vae_py_module()
  keras <- .keras()
  if (!is.null(seed)) keras$utils$set_random_seed(as.integer(seed))

  m <- mod$VAEReg(
    input_dim  = as.integer(input_dim),
    hidden_enc = reticulate::tuple(as.list(as.integer(hidden_enc))),
    hidden_dec = reticulate::tuple(as.list(as.integer(hidden_dec))),
    latent_dim = as.integer(latent_dim),
    dropout    = as.numeric(dropout),
    beta_kl    = as.numeric(beta_kl),
    alpha_y    = as.numeric(alpha_y),
    l2         = as.numeric(l2)
  )
  m$compile(optimizer = keras$optimizers$Adam(learning_rate = as.numeric(lr)))
  # Create the weights now, so the model can be summarised or saved before fitting
  m$build(reticulate::tuple(NULL, as.integer(input_dim)))
  m
}
