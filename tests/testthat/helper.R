skip_if_no_tf <- function() {
  skip_on_cran()
  skip_if_not(vae_available(), "TensorFlow/Keras not available")
}

toy_data <- function(n = 600, p = 120, seed = 1) {
  set.seed(seed)
  X <- matrix(stats::rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:5] %*% c(1, -1, 0.5, 0.5, 1) + stats::rnorm(n, sd = 0.2))
  list(X = X, y = y)
}

r2 <- function(y, p) 1 - sum((y - p)^2) / sum((y - mean(y))^2)
