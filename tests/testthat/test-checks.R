# Checks that run without Python
test_that("vae_build() rejects bad arguments before touching Python", {
  expect_error(vae_build(0), "input_dim")
  expect_error(vae_build(10.5), "input_dim")
  expect_error(vae_build(10, hidden_enc = c(32, 0)), "hidden_enc")
  expect_error(vae_build(10, latent_dim = -1), "latent_dim")
  expect_error(vae_build(10, dropout = 1), "dropout")
  expect_error(vae_build(10, lr = 0), "lr")
  expect_error(vae_build(10, beta_kl = -1), "beta_kl")
  expect_error(vae_build(10, l2 = NA), "l2")
})

test_that("vae_fit() and friends reject objects that are not VAEReg models", {
  expect_error(vae_fit(list(), matrix(0, 3, 2), 1:3), "vae_build")
  expect_error(vae_predict(lm(dist ~ speed, cars), matrix(0, 3, 2)), "vae_build")
})

# Checks that need a fitted model
test_that("all inputs are checked before the model is changed", {
  skip_if_no_tf()
  d <- toy_data(n = 60, p = 5)
  m <- vae_build(5L, latent_dim = 2L, hidden_enc = 8L, hidden_dec = 8L, seed = 1L)
  yInf <- d$y; yInf[1] <- Inf
  expect_error(vae_fit(m, d$X, yInf), "finite")
  XInf <- d$X; XInf[2, 2] <- -Inf
  expect_error(vae_fit(m, XInf, d$y), "finite")
  expect_error(vae_fit(m, d$X, factor(d$y)), "numeric")
  expect_error(vae_fit(m, d$X, d$y, X_val = d$X), "both")
  expect_error(vae_fit(m, d$X, d$y, X_val = d$X, y_val = d$y[-1]), "y_val")
  yv <- d$y; yv[3] <- NA
  expect_error(vae_fit(m, d$X, d$y, X_val = d$X, y_val = yv), "y_val")
  expect_error(vae_fit(m, d$X, d$y, X_val = d$X, y_val = d$y, validation_split = 0.2), "not both")
  expect_error(vae_fit(m, d$X, d$y, epochs = 0), "epochs")
  # nothing above changed the model
  expect_error(vae_predict(m, d$X), "not been fitted")
})

test_that("an unfitted model cannot predict, and history explains why it is missing", {
  skip_if_no_tf()
  m <- vae_build(5L, latent_dim = 2L, hidden_enc = 8L, hidden_dec = 8L, seed = 1L)
  expect_error(vae_predict(m, matrix(0, 2, 5)), "not been fitted")
  expect_error(vae_encode(m, matrix(0, 2, 5)), "not been fitted")
  expect_error(vae_history(m), "not been fitted")
  d <- toy_data(n = 60, p = 5)
  vae_fit(m, d$X, d$y, epochs = 2L)
  f <- tempfile(fileext = ".keras"); on.exit(unlink(f))
  vae_save(m, f)
  m2 <- vae_load(f)
  expect_equal(vae_predict(m2, d$X), vae_predict(m, d$X), tolerance = 1e-6)
  expect_error(vae_history(m2), "not saved")
})

test_that("columns are matched by name and a single sample can be a vector", {
  skip_if_no_tf()
  d <- toy_data(n = 80, p = 6)
  X <- d$X; colnames(X) <- paste0("b", 1:6)
  m <- vae_build(6L, latent_dim = 2L, hidden_enc = 8L, hidden_dec = 8L, seed = 1L)
  vae_fit(m, X, d$y, epochs = 2L)
  p <- vae_predict(m, X)
  expect_equal(vae_predict(m, X[, 6:1]), p, tolerance = 1e-6)                   # reordered columns
  bad <- X; colnames(bad)[1] <- "zz"
  expect_error(vae_predict(m, bad), "column names")
  expect_equal(vae_predict(m, X[1, ]), p[1], tolerance = 1e-5)                   # one sample, as a vector
  expect_equal(nrow(vae_encode(m, X[1, ])), 1L)
  f <- tempfile(fileext = ".keras"); on.exit(unlink(f))
  vae_save(m, f)
  expect_error(vae_predict(vae_load(f), bad), "column names")    # names survive saving
})

test_that("a second fit with new data rescales without errors", {
  skip_if_no_tf()
  d <- toy_data(n = 120, p = 6)
  m <- vae_build(6L, latent_dim = 2L, hidden_enc = 8L, hidden_dec = 8L, seed = 1L)
  vae_fit(m, d$X, d$y, epochs = 2L)
  expect_silent(vae_fit(m, d$X * 10 + 3, d$y * 2, epochs = 2L))
  expect_true(all(is.finite(vae_predict(m, d$X))))
})

test_that("scale_x options store the expected scaling", {
  skip_if_no_tf()
  d <- toy_data(n = 60, p = 5); d$X <- d$X[, 1:4]
  X <- sweep(d$X, 2, c(1, 2, 5, 10), "*")
  get <- function(m) list(m = as.numeric(reticulate::py_to_r(m$x_mean$numpy())),
                          s = as.numeric(reticulate::py_to_r(m$x_sd$numpy())))
  m <- vae_build(4L, latent_dim = 2L, hidden_enc = 8L, hidden_dec = 8L, seed = 1L)
  vae_fit(m, X, d$y, epochs = 1L)                          # default: global
  g <- get(m)
  expect_equal(g$m, unname(colMeans(X)), tolerance = 1e-5)
  expect_equal(length(unique(round(g$s, 5))), 1L)
  vae_fit(m, X, d$y, epochs = 1L, scale_x = "band")
  expect_equal(get(m)$s, unname(apply(X, 2, sd)), tolerance = 1e-5)
  vae_fit(m, X, d$y, epochs = 1L, scale_x = FALSE)
  expect_equal(get(m), list(m = rep(0, 4), s = rep(1, 4)))
  expect_error(vae_fit(m, X, d$y, scale_x = "other"), "should be one of")
})
