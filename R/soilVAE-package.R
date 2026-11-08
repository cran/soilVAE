#' soilVAE: supervised variational autoencoder regression
#'
#' soilVAE predicts a continuous property (for example soil carbon) from
#' high-dimensional predictors such as reflectance spectra. An encoder maps
#' each spectrum to a Gaussian latent space, a decoder reconstructs the
#' spectrum, and a regression head predicts the property from the latent mean.
#' The model runs in 'Python' ('TensorFlow' and 'Keras') through 'reticulate'.
#'
#' @section Workflow:
#' \enumerate{
#'   \item Once: \code{vae_install()} installs the 'Python' backend, which
#'     soilVAE then finds in every session. \code{vae_available()} checks it;
#'     \code{vae_configure()} selects another environment.
#'   \item \code{vae_build()} creates a model; \code{vae_fit()} trains it
#'     (standardising predictors and response, with early stopping on held-out
#'     data); \code{vae_history()} returns the training curves.
#'   \item \code{vae_predict()} predicts in the original units;
#'     \code{vae_encode()} returns latent embeddings.
#'   \item \code{vae_save()} / \code{vae_load()} store and reload a fitted model.
#'   \item \code{tune_vae_train_val()} and \code{select_best_from_grid()} tune
#'     settings on a train/validation split.
#' }
#'
#' Spectral preprocessing (for example absorbance and SNV, see the
#' \pkg{prospectr} package) is left to the user. The package contains code
#' only; the vignette uses the \code{NIRsoil} data of \pkg{prospectr}.
#'
#' @keywords internal
"_PACKAGE"
