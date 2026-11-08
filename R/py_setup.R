# Internal: the Python module that defines VAEReg (inst/python/vae.py),
# imported once per session. Importing it also registers VAEReg with Keras,
# which vae_load() needs.
.soilvae_env <- new.env(parent = emptyenv())

vae_py_module <- function() {
  if (is.null(.soilvae_env$module)) {
    path <- system.file("python", "vae.py", package = "soilVAE")
    if (path == "") stop("Could not find inst/python/vae.py inside the package.", call. = FALSE)
    .soilvae_env$module <- reticulate::import_from_path("vae", path = dirname(path),
                                                        convert = FALSE)
  }
  .soilvae_env$module
}

.keras <- function() reticulate::import("keras", convert = FALSE)
