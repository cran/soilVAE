.onLoad <- function(libname, pkgname) {
  # Prefer the environment made by vae_install(), unless the user chooses
  # another one (vae_configure(), RETICULATE_PYTHON, ...). This only records a
  # preference: it does not start Python.
  try(if (!reticulate::py_available(initialize = FALSE) &&
          reticulate::virtualenv_exists("r-soilvae"))
        reticulate::use_virtualenv("r-soilvae", required = FALSE),
      silent = TRUE)
}
