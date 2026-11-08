#' Select the Python environment for soilVAE
#'
#' Call it at the start of an R session, before any other soilVAE function:
#' once 'Python' has started, 'reticulate' cannot switch to another one. It is
#' needed only for an environment other than \code{"r-soilvae"} (the one
#' \code{vae_install()} creates and soilVAE uses by default).
#'
#' @param python Path to a 'Python' executable.
#' @param venv Name or path of a virtual environment.
#' @param conda Name of a conda environment.
#' @return \code{TRUE}, invisibly.
#' @examples
#' \dontrun{
#'   vae_configure(venv = "my-tf-env")
#'   vae_available()
#' }
#' @export
vae_configure <- function(python = NULL, venv = NULL, conda = NULL) {
  if (sum(!vapply(list(python, venv, conda), is.null, logical(1))) > 1L)
    stop("Give only one of python, venv and conda.", call. = FALSE)
  if (!is.null(python)) {
    reticulate::use_python(python, required = TRUE)
  } else if (!is.null(venv)) {
    reticulate::use_virtualenv(venv, required = TRUE)
  } else if (!is.null(conda)) {
    reticulate::use_condaenv(conda, required = TRUE)
  }
  invisible(TRUE)
}
