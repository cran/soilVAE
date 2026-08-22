#' Soil spectroscopy example dataset used in the soilVAE vignettes
#'
#' A small soil spectroscopy dataset packaged with **soilVAE** for demonstrating
#' typical spectral preprocessing (reflectance \eqn{\rightarrow} absorbance,
#' resampling, SNV, smoothing) and for comparing a classic PLS baseline model
#' against supervised VAE regression via \pkg{soilVAE}.
#'
#' The dataset comprises 391 soil samples from the soil survey of the
#' wheat-belt of southern New South Wales and northern Victoria, Australia,
#' described in Geeves et al. (1994).
#'
#' @docType data
#' @name datsoilspc
#'
#' @format A data.frame with 391 rows and 5 variables:
#' \describe{
#'   \item{clay}{Clay content (\%).}
#'   \item{silt}{Silt content (\%).}
#'   \item{sand}{Sand content (\%).}
#'   \item{TotalCarbon}{Total carbon (g / 100 g).}
#'   \item{spc}{Numeric matrix (391 \eqn{\times} 2151) of vis-NIR reflectance
#'     spectra (350--2500 nm); column names are the wavelengths in nm.}
#' }
#'
#' @source Redistributed unmodified from the \pkg{soilspec} package by
#'   Alexandre M. J.-C. Wadoux (MIT license, (c) 2020),
#'   \url{https://github.com/AlexandreWadoux/soilspec}, companion material to
#'   Wadoux et al. (2021), \emph{Soil Spectral Inference with R}, Springer.
#'   See the package's \code{COPYRIGHTS} file for details.
#'
#' @details
#' The dataset is intended for examples and unit-sized demonstrations.
#' It is not meant to be a comprehensive soil spectral library.
#'
#' @references
#' Geeves, G.W., Cresswell, H.P., Murphy, B.W., Gessler, P.I., Chartres, C.J.,
#' Little, I.P., Bowman, G.M. (1994). Physical, chemical and morphological
#' properties of soils in the wheat-belt of southern NSW and northern Victoria.
#' NSW Department of Conservation and Land Management / CSIRO Division of
#' Soils, Australia.
#'
#' Wadoux, A.M.J.-C., Malone, B., Minasny, B., Fajardo, M., McBratney, A.B.
#' (2021). Soil Spectral Inference with R. Springer, Cham.
#'
#' @examples
#' data("datsoilspc", package = "soilVAE")
#' str(datsoilspc)
#'
#' # basic plot of reflectance spectra
#' spc <- as.matrix(datsoilspc$spc)
#' wav <- as.numeric(colnames(spc))
#' matplot(wav, t(spc), type = "l", lty = 1,
#'         xlab = "Wavelength / nm", ylab = "Reflectance")
#'
#' @keywords datasets
NULL
