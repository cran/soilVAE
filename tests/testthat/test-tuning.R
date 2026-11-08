test_that("select_best_from_grid picks the expected row", {
  tdf <- data.frame(cfg_id = 1:3, RMSE_val = c(0.5, 0.3, 0.4),
                    R2_val = c(0.8, 0.9, 0.85), RPIQ_val = c(2.0, 3.0, 2.5))
  expect_equal(select_best_from_grid(tdf, "rmse")$best$cfg_id, 2L)
  expect_equal(select_best_from_grid(tdf, "r2")$best$cfg_id, 2L)
  expect_equal(select_best_from_grid(tdf, "euclid")$best$cfg_id, 2L)
  expect_error(select_best_from_grid(tdf[, 1:2]), "missing columns")
  tdf$RMSE_val <- NA_real_; tdf$R2_val <- NA_real_; tdf$RPIQ_val <- NA_real_
  expect_error(select_best_from_grid(tdf, "rmse"), "finite")
  tdf$RMSE_val <- c(NA, 0.4, 0.3)
  expect_equal(select_best_from_grid(tdf, "rmse")$best$cfg_id, 3L)
})

test_that("tune_vae_train_val is reproducible", {
  skip_if_no_tf()
  d <- toy_data(n = 200, p = 30)
  grid <- data.frame(latent_dim = c(4L, 8L), dropout = 0.1, lr = 1e-3,
                     beta_kl = 1e-3, alpha_y = 1, epochs = 5L,
                     batch_size = 50L, patience = 3L)
  grid$hidden_enc <- list(c(32L, 16L), 32L)
  grid$hidden_dec <- list(c(16L, 32L), 32L)
  run <- function() tune_vae_train_val(d$X[1:150, ], d$y[1:150], d$X[151:200, ],
                                       d$y[151:200], seed = 5, grid_vae = grid)$tuning_df
  a <- run(); b <- run()
  expect_equal(nrow(a), 2L)
  expect_equal(a$RMSE_val, b$RMSE_val, tolerance = 1e-5)
})
