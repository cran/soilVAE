#' Internal check: reticulate + TensorFlow availability
#' @noRd
.soilvae_assert_tf <- function() {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required to use soilVAE.", call. = FALSE)
  }

  # Avoid importing tensorflow during package load; check lazily.
  tf_ok <- FALSE
  tf_ok <- tryCatch({
    reticulate::py_module_available("tensorflow")
  }, error = function(e) FALSE)

  if (!isTRUE(tf_ok)) {
    stop(
      "TensorFlow (Python) was not found. Please install TensorFlow in your reticulate environment.",
      call. = FALSE
    )
  }

  invisible(TRUE)
}
