test_that("the package ships code only, no datasets", {
  expect_length(utils::data(package = "soilVAE")$results[, "Item"], 0L)
})
