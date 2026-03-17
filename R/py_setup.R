# internal: load vae.py from inst/python
vae_py_module <- function() {
  path <- system.file("python", "vae.py", package = "soilVAE")
  if (path == "") stop("Could not find inst/python/vae.py inside the package.")
  reticulate::source_python(path)
  invisible(TRUE)
}
