#' Install the Python backend for soilVAE
#'
#' Creates a 'Python' virtual environment (or conda environment) and installs
#' 'TensorFlow' and 'Keras' in it (about 1 GB of downloads). Run it once.
#' soilVAE uses the \code{"r-soilvae"} environment automatically in later
#' sessions; for another name, call \code{vae_configure(venv = envname)} (or
#' \code{conda = envname}) at the start of each session.
#'
#' If 'Python' is already running in the R session, restart R after
#' installing.
#'
#' @param envname Name of the environment to create or reuse.
#' @param method \code{"virtualenv"} (default) or \code{"conda"}.
#' @param python_version 'Python' version for a new environment. The default
#'   uses any installed 'Python' from 3.9 to 3.13 for a virtual environment,
#'   and 3.11 for conda.
#' @param ... Further arguments passed to \code{reticulate::py_install()}.
#' @return The environment name, invisibly.
#' @examples
#' \dontrun{
#'   vae_install()
#'   vae_available()
#' }
#' @export
vae_install <- function(envname = "r-soilvae", method = c("virtualenv", "conda"),
                        python_version = NULL, ...) {
  method <- match.arg(method)
  pkgs <- c("tensorflow>=2.16", "keras>=3")
  if (method == "virtualenv") {
    if (!reticulate::virtualenv_exists(envname))
      reticulate::virtualenv_create(envname,
                                    version = python_version %||% ">=3.9,<3.14")
  } else {
    if (!envname %in% reticulate::conda_list()$name)
      reticulate::conda_create(envname, python_version = python_version %||% "3.11")
  }
  reticulate::py_install(pkgs, envname = envname, method = method, pip = TRUE, ...)
  if (envname == "r-soilvae") {
    message("Installed. soilVAE will use this environment in new R sessions.")
  } else {
    message("Installed. Start each session with vae_configure(",
            if (method == "virtualenv") "venv" else "conda", " = \"", envname, "\").")
  }
  if (reticulate::py_available(initialize = FALSE))
    message("Python is already running in this session: restart R to use it.")
  invisible(envname)
}

`%||%` <- function(a, b) if (is.null(a)) b else a
