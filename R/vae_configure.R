#' Configure Python / reticulate for soilVAE
#'
#' @param python Path to python executable (optional).
#' @param venv Name of virtualenv to use (optional).
#' @param conda Name of conda env to use (optional).
#' @return TRUE invisibly.
#' @examples
#' \dontrun{
#'   # Let reticulate auto-detect Python
#'   vae_configure()
#'
#'   # Or point to an existing virtual environment
#'   vae_configure(venv = "r-soilvae")
#' }
#' @export
vae_configure <- function(python = NULL, venv = NULL, conda = NULL) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required. Please install it.", call. = FALSE)
  }

  if (!is.null(python)) {
    reticulate::use_python(python, required = TRUE)
  } else if (!is.null(venv)) {
    reticulate::use_virtualenv(venv, required = TRUE)
  } else if (!is.null(conda)) {
    reticulate::use_condaenv(conda, required = TRUE)
  }
  invisible(TRUE)
}
