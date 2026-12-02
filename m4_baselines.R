args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, packageVersion("forecast") == "8.2")
suppressPackageStartupMessages(library(forecast))

forecast_m4 <- function(history, h = 18L, period = 12L) {
  series <- ts(history, frequency = period)
  n <- length(series)
  seasonal <- FALSE
  if (n >= 3L * period) {
    rho <- as.numeric(acf(series, lag.max = period, plot = FALSE)$acf)[-1L]
    seasonal <- isTRUE(abs(rho[period]) > 1.645 * sqrt((1 + 2 * sum(rho[-period]^2)) / n))
  }
  factors <- rep(1, h)
  if (seasonal) {
    seasonal_component <- decompose(series, type = "multiplicative")$seasonal
    series <- series / seasonal_component
    factors <- rep(tail(seasonal_component, period), length.out = h)
  }
  trend <- lm(as.numeric(series) ~ time_index, data = data.frame(time_index = seq_len(n)))
  trend_future <- predict(trend, newdata = data.frame(time_index = n + seq_len(h)))
  theta_series <- 2 * series - fitted(trend)
  theta <- pmax(0, (trend_future + ses(theta_series, h = h)$mean) / 2)
  combination <- (
    ses(series, h = h)$mean + holt(series, h = h, damped = FALSE)$mean +
      holt(series, h = h, damped = TRUE)$mean
  ) / 3
  c(
    rep(tail(history, period), length.out = h),
    as.numeric(tail(series, 1)) * factors,
    theta * factors,
    combination * factors
  )
}

prepare_row <- function(line) {
  fields <- strsplit(line, ",", fixed = TRUE)[[1L]][-1L]
  history <- as.numeric(trimws(fields[nzchar(fields)], which = "both", whitespace = '"'))
  stopifnot(all(is.finite(history)))
  unlist(lapply(c(54L, 36L, 18L, 0L), function(offset) {
    origin <- length(history) - offset
    if (origin < 36L) return(rep(NaN, 4L * 18L))
    forecast_m4(history[seq_len(origin)])
  }), use.names = FALSE)
}

lines <- readLines(args[1L])[-1L]
output <- file(args[2L], "wb")
workers <- as.integer(args[3L])
for (start in seq(1L, length(lines), by = 1000L)) {
  rows <- start:min(start + 999L, length(lines))
  fits <- parallel::mclapply(lines[rows], prepare_row, mc.cores = workers)
  failures <- vapply(fits, inherits, logical(1L), "try-error")
  if (any(failures)) stop(fits[[which(failures)[1L]]])
  writeBin(unlist(fits, use.names = FALSE), output, size = 8L, endian = "little")
  if (start %% 8000L == 1L) message("M4 baselines: ", max(rows), "/", length(lines))
}
close(output)
