test_that("predictions are deterministic", {
  skip_if_no_tf()
  d <- toy_data()
  m <- vae_build(ncol(d$X), seed = 1L)
  vae_fit(m, d$X, d$y, epochs = 5L)
  expect_identical(vae_predict(m, d$X), vae_predict(m, d$X))
  expect_identical(vae_encode(m, d$X), vae_encode(m, d$X))
})

test_that("a single hidden layer is accepted", {
  skip_if_no_tf()
  d <- toy_data(n = 100, p = 20)
  m <- vae_build(ncol(d$X), hidden_enc = 32L, hidden_dec = 32L, latent_dim = 4L, seed = 1L)
  expect_no_error(vae_fit(m, d$X, d$y, epochs = 2L))
  expect_length(vae_predict(m, d$X), 100L)
})

test_that("the reconstruction term does not swamp the regression term", {
  # Summing the reconstruction error over p features made it ~p times larger
  # than the regression error (176 vs 0.68 for p = 200 in 0.1.10).
  skip_if_no_tf()
  d <- toy_data(p = 400)
  m <- vae_build(ncol(d$X), seed = 1L)
  vae_fit(m, d$X, d$y, epochs = 1L)
  h <- vae_history(m)
  expect_lt(h$recon_loss[1], 5)
  expect_lt(h$recon_loss[1] / h$y_loss[1], 20)
})

test_that("default settings learn a simple relationship", {
  skip_if_no_tf()
  d <- toy_data(n = 900)
  tr <- 1:600; va <- 601:750; te <- 751:900
  m <- vae_build(ncol(d$X), seed = 1L)
  vae_fit(m, d$X[tr, ], d$y[tr], d$X[va, ], d$y[va], epochs = 150L, patience = 15L)
  # PLS reaches ~0.99 on this linear toy; a VAE on 600 samples should exceed
  # 0.8 (0.1.10 defaults ranged 0.75-0.87 across seeds)
  expect_gt(r2(d$y[te], vae_predict(m, d$X[te, ])), 0.8)
})

test_that("predictions come back in the original units of y", {
  skip_if_no_tf()
  d <- toy_data()
  y <- 1000 + 250 * d$y
  m <- vae_build(ncol(d$X), seed = 1L)
  vae_fit(m, d$X, y, epochs = 30L)
  p <- vae_predict(m, d$X)
  # same location and spread as y, not as the standardised target
  expect_lt(abs(mean(p) - mean(y)) / stats::sd(y), 0.25)
  expect_gt(stats::sd(p) / stats::sd(y), 0.6)
  expect_gt(stats::cor(p, y), 0.7)
})

test_that("early stopping watches the validation prediction loss", {
  skip_if_no_tf()
  d <- toy_data()
  m <- vae_build(ncol(d$X), seed = 1L)
  vae_fit(m, d$X[1:400, ], d$y[1:400], d$X[401:600, ], d$y[401:600],
          epochs = 200L, patience = 3L)
  h <- vae_history(m)
  expect_true("val_y_loss" %in% names(h))
  expect_lt(length(h$val_y_loss), 200L)   # stopped early
})

test_that("a fitted model survives save and load", {
  skip_if_no_tf()
  d <- toy_data(n = 200, p = 30)
  m <- vae_build(ncol(d$X), latent_dim = 4L, seed = 1L)
  vae_fit(m, d$X, 50 + 10 * d$y, epochs = 5L)
  f <- tempfile(fileext = ".keras"); on.exit(unlink(f))
  vae_save(m, f)
  m2 <- vae_load(f)
  expect_equal(vae_predict(m2, d$X), vae_predict(m, d$X), tolerance = 1e-6)
})

test_that("a seed makes a fit reproducible", {
  skip_if_no_tf()
  d <- toy_data(n = 200, p = 30)
  fit_once <- function() {
    m <- vae_build(ncol(d$X), latent_dim = 4L, seed = 7L)
    vae_fit(m, d$X, d$y, epochs = 5L, batch_size = 200L)
    vae_predict(m, d$X)
  }
  expect_equal(fit_once(), fit_once(), tolerance = 1e-5)
})

test_that("input checks catch mismatched or missing data", {
  skip_if_no_tf()
  m <- vae_build(5L, latent_dim = 2L, seed = 1L)
  expect_error(vae_fit(m, matrix(0, 4, 5), 1:3), "length 3")
  expect_error(vae_fit(m, matrix(NA_real_, 3, 5), 1:3), "finite")
})
