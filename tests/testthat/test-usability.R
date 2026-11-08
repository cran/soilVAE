test_that("vae_available() returns a single logical", {
  expect_type(vae_available(), "logical")
  expect_length(vae_available(), 1L)
})

test_that("predictors on raw scales are standardised inside the model", {
  skip_if_no_tf()
  d <- toy_data(n = 900)
  Xraw <- sweep(d$X * 250, 2, seq(0, 5000, length.out = ncol(d$X)), "+")   # large, uneven scales
  tr <- 1:600; va <- 601:750; te <- 751:900
  m <- vae_build(ncol(Xraw), seed = 1L)
  vae_fit(m, Xraw[tr, ], d$y[tr], Xraw[va, ], d$y[va], epochs = 150L, patience = 15L)
  expect_gt(r2(d$y[te], vae_predict(m, Xraw[te, ])), 0.8)
})

test_that("the stored input scaling survives save and load", {
  skip_if_no_tf()
  d <- toy_data(n = 200, p = 30)
  X <- d$X * 100 + 7
  m <- vae_build(ncol(X), latent_dim = 4L, seed = 1L)
  vae_fit(m, X, d$y, epochs = 5L)
  f <- tempfile(fileext = ".keras"); on.exit(unlink(f))
  vae_save(m, f)
  expect_equal(vae_predict(vae_load(f), X), vae_predict(m, X), tolerance = 1e-6)
})

test_that("new data are checked against the model", {
  skip_if_no_tf()
  d <- toy_data(n = 100, p = 10)
  m <- vae_build(10L, latent_dim = 2L, hidden_enc = 16L, hidden_dec = 16L, seed = 1L)
  vae_fit(m, d$X, d$y, epochs = 2L)
  expect_error(vae_predict(m, d$X[, 1:9]), "10")
  Xna <- d$X; Xna[1, 1] <- NA
  expect_error(vae_predict(m, Xna), "finite")
  df <- as.data.frame(d$X)
  expect_equal(vae_predict(m, df), vae_predict(m, d$X))
  df$txt <- "a"
  expect_error(vae_predict(m, df), "numeric")
})

test_that("validation_split enables early stopping without X_val", {
  skip_if_no_tf()
  d <- toy_data(n = 300, p = 20)
  m <- vae_build(20L, latent_dim = 4L, seed = 1L)
  set.seed(1)
  vae_fit(m, d$X, d$y, validation_split = 0.2, epochs = 200L, patience = 3L)
  h <- vae_history(m)
  expect_true("val_y_loss" %in% names(h))
  expect_lt(length(h$val_y_loss), 200L)
  expect_error(vae_fit(m, d$X, d$y, validation_split = 1), "validation_split")
})

test_that("an incomplete tuning grid is rejected with a clear message", {
  skip_if_no_tf()
  d <- toy_data(n = 60, p = 5)
  expect_error(tune_vae_train_val(d$X[1:40, ], d$y[1:40], d$X[41:60, ], d$y[41:60],
                                  grid_vae = data.frame(latent_dim = 2L)),
               "missing columns")
})
