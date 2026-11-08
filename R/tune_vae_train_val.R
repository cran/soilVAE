#' Tune VAEReg on a train/validation split
#'
#' @param X_tr Train predictors matrix.
#' @param y_tr Train response numeric.
#' @param X_va Validation predictors matrix.
#' @param y_va Validation response numeric.
#' @param seed Integer seed. Configuration \code{i} is built with seed
#'   \code{seed + i}, so a tuning run is reproducible.
#' @param grid_vae Data frame with required columns: \code{hidden_enc} (list), \code{hidden_dec} (list),
#'   \code{latent_dim}, \code{dropout}, \code{lr}, \code{beta_kl}, \code{alpha_y}, \code{epochs}, \code{batch_size}, \code{patience};
#'   optionally \code{l2} (default \code{1e-4}).
#' @return A list with \code{grid} (input grid) and \code{tuning_df} (metrics per config).
#' @examples
#' \donttest{
#' if (vae_available()) {
#'   X <- matrix(rnorm(1500), nrow = 150, ncol = 10)
#'   y <- X[, 1] - X[, 2] + rnorm(150, sd = 0.1)
#'   grid <- data.frame(latent_dim = c(2L, 4L), dropout = 0.1, lr = 5e-4,
#'                      beta_kl = 1e-3, alpha_y = 1, epochs = 5L,
#'                      batch_size = 50L, patience = 3L)
#'   grid$hidden_enc <- list(16L, 16L)
#'   grid$hidden_dec <- list(16L, 16L)
#'   res <- tune_vae_train_val(X[1:100, ], y[1:100], X[101:150, ], y[101:150],
#'                             seed = 1, grid_vae = grid)
#'   res$tuning_df[, c("latent_dim", "R2_val", "RMSE_val")]
#' }
#' }
#' @export
tune_vae_train_val <- function(X_tr, y_tr, X_va, y_va, seed = 123, grid_vae) {

  .soilvae_assert_tf()

  grid <- as.data.frame(grid_vae, stringsAsFactors = FALSE)
  if (nrow(grid) < 1L) stop("grid_vae has no rows.", call. = FALSE)
  need <- c("hidden_enc", "hidden_dec", "latent_dim", "dropout", "lr", "beta_kl",
            "alpha_y", "epochs", "batch_size", "patience")
  miss <- setdiff(need, names(grid))
  if (length(miss))
    stop("grid_vae is missing columns: ", paste(miss, collapse = ", "), call. = FALSE)
  if (!is.list(grid$hidden_enc) || !is.list(grid$hidden_dec))
    stop("grid_vae$hidden_enc and $hidden_dec must be list columns ",
         "(e.g. grid$hidden_enc <- list(c(512L, 256L))).", call. = FALSE)
  ncfg <- nrow(grid)
  rows <- vector("list", ncfg)

  for (i in seq_len(ncfg)) {
    g <- grid[i, , drop = FALSE]

    # Free the previous configuration's graph and memory
    .keras()$backend$clear_session()
    m <- vae_build(
      input_dim  = ncol(X_tr),
      hidden_enc = g$hidden_enc[[1]],
      hidden_dec = g$hidden_dec[[1]],
      latent_dim = as.integer(g$latent_dim),
      dropout    = as.numeric(g$dropout),
      lr         = as.numeric(g$lr),
      beta_kl    = as.numeric(g$beta_kl),
      alpha_y    = as.numeric(g$alpha_y),
      l2         = if (!is.null(g$l2)) as.numeric(g$l2) else 1e-4,
      seed       = as.integer(seed) + i
    )

    vae_fit(
      model = m,
      X = X_tr, y = y_tr,
      X_val = X_va, y_val = y_va,
      epochs = as.integer(g$epochs),
      batch_size = as.integer(g$batch_size),
      patience = as.integer(g$patience),
      verbose = 0L
    )

    yhat <- vae_predict(m, X_va)

    ok <- is.finite(yhat)
    yy <- as.numeric(y_va)[ok]; pp <- yhat[ok]

    mse <- mean((yy - pp)^2)
    rmse <- sqrt(mse)
    ss_res <- sum((yy - pp)^2)
    ss_tot <- sum((yy - mean(yy))^2)
    r2 <- ifelse(ss_tot == 0, NA_real_, 1 - ss_res / ss_tot)
    rpiq <- stats::IQR(yy, na.rm = TRUE) / rmse

    rows[[i]] <- data.frame(
      cfg_id = i,
      RMSE_val = rmse,
      MSE_val  = mse,
      R2_val   = r2,
      RPIQ_val = rpiq,
      latent_dim = as.integer(g$latent_dim),
      dropout = as.numeric(g$dropout),
      lr      = as.numeric(g$lr),
      beta_kl = as.numeric(g$beta_kl),
      alpha_y = as.numeric(g$alpha_y),
      l2      = if (!is.null(g$l2)) as.numeric(g$l2) else 1e-4,
      epochs = as.integer(g$epochs),
      batch_size = as.integer(g$batch_size),
      patience = as.integer(g$patience),
      hidden_enc_str = paste(g$hidden_enc[[1]], collapse = "-"),
      hidden_dec_str = paste(g$hidden_dec[[1]], collapse = "-"),
      stringsAsFactors = FALSE
    )
  }

  tuning_df <- do.call(rbind, rows)
  list(grid = grid_vae, tuning_df = tuning_df)
}

#' Select the best configuration from a tuning table
#'
#' @param tuning_df Data frame containing \code{RMSE_val}, \code{R2_val}, and \code{RPIQ_val}.
#' @param selection_metric One of: \code{"euclid"}, \code{"rmse"}, \code{"r2"}, \code{"rpiq"}.
#' @return List with \code{best} (one-row data frame) and \code{best_score}.
#' @examples
#' tuning_df <- data.frame(
#'   cfg_id   = 1:3,
#'   RMSE_val = c(0.5, 0.3, 0.4),
#'   R2_val   = c(0.8, 0.9, 0.85),
#'   RPIQ_val = c(2.0, 3.0, 2.5)
#' )
#' best <- select_best_from_grid(tuning_df, selection_metric = "rmse")
#' best$best
#' @export
select_best_from_grid <- function(tuning_df, selection_metric = c("euclid", "rmse", "r2", "rpiq")) {

  selection_metric <- match.arg(selection_metric)
  df <- as.data.frame(tuning_df)

  req <- c("RMSE_val", "R2_val", "RPIQ_val")
  miss <- setdiff(req, names(df))
  if (length(miss) > 0) {
    stop("select_best_from_grid(): missing columns: ", paste(miss, collapse = ", "), call. = FALSE)
  }

  ok <- is.finite(df$RMSE_val) & (selection_metric %in% c("rmse") |
          (is.finite(df$R2_val) & is.finite(df$RPIQ_val)))
  if (selection_metric == "r2")   ok <- is.finite(df$R2_val)
  if (selection_metric == "rpiq") ok <- is.finite(df$RPIQ_val)
  if (!any(ok))
    stop("select_best_from_grid(): no configuration has finite values of the ",
         "selection metric.", call. = FALSE)
  df <- df[ok, , drop = FALSE]

  if (selection_metric == "rmse") {
    best_i <- which.min(df$RMSE_val)
    best_score <- df$RMSE_val[best_i]

  } else if (selection_metric == "r2") {
    best_i <- which.max(df$R2_val)
    best_score <- df$R2_val[best_i]

  } else if (selection_metric == "rpiq") {
    best_i <- which.max(df$RPIQ_val)
    best_score <- df$RPIQ_val[best_i]

  } else {
    rmse_min <- min(df$RMSE_val, na.rm = TRUE)
    rmse_max <- max(df$RMSE_val, na.rm = TRUE)
    rmse_n <- (df$RMSE_val - rmse_min) / ((rmse_max - rmse_min) + 1e-12)

    r2_n <- pmin(pmax(df$R2_val, 0), 1)

    rpiq_min <- min(df$RPIQ_val, na.rm = TRUE)
    rpiq_max <- max(df$RPIQ_val, na.rm = TRUE)
    rpiq_n <- (df$RPIQ_val - rpiq_min) / ((rpiq_max - rpiq_min) + 1e-12)

    df$EUCLID_val <- sqrt((rmse_n - 0)^2 + (r2_n - 1)^2 + (rpiq_n - 1)^2)

    best_i <- which.min(df$EUCLID_val)
    best_score <- df$EUCLID_val[best_i]
  }

  list(best = df[best_i, , drop = FALSE], best_score = best_score)
}
