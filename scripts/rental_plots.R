# Rental-model figures: the N = 5000 example (lambda = 1 and 10), and RMSE for small N.
#
# usage: Rscript scripts/rental_plots.R <results_dir> <figures_dir>
#
# Time is continuous time, as in Johari et al.: steps / (N (lambda + mu)), with mu = 1.
#
# <results_dir> holds {setting}.csv[.gz] (seed, t, estimator, estimate) and {setting}_truth.csv.
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(purrr)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
fig <- args[2]
dir.create(fig, showWarnings = FALSE, recursive = TRUE)

settings <- sub("_truth\\.csv$", "", list.files(dir, "_truth\\.csv$"))
truth <- map_dfr(set_names(settings), \(s) read_csv(file.path(dir, paste0(s, "_truth.csv")),
                                                    col_types = cols(.default = "d")), .id = "setting")
runs <- map_dfr(set_names(settings), function(s) {
  path <- file.path(dir, paste0(s, ".csv"))
  if (!file.exists(path)) path <- paste0(path, ".gz")
  read_csv(path, col_types = "iicd", na = c("", "NA", "NaN"))
}, .id = "setting") |>
  inner_join(transmute(truth, setting, N, ate, rate = N * (lam + 1)), by = "setting") |>
  mutate(missing = is.na(estimate), estimate = coalesce(estimate, 0))   # singular system: report 0

curves <- runs |>
  group_by(setting, N, ate, rate, estimator, t) |>
  summarise(n = n(), mean = mean(estimate), sd = sd(estimate), missing = mean(missing),
            rmse = sqrt(mean((estimate - ate)^2)),
            se = sd((estimate - ate)^2) / sqrt(n()) / (2 * rmse), .groups = "drop")

last <- curves |> group_by(setting) |> filter(t == max(t)) |> ungroup()
limits <- truth |>
  transmute(setting, Naive = naive, DQ = dq, `OPE (LSTD)` = ate, `OPE (TD)` = ate,
            `TSRI-1` = tsri1, `TSRI-2` = tsri2) |>
  pivot_longer(-setting, names_to = "estimator", values_to = "limit")
last |>
  inner_join(limits, by = c("setting", "estimator")) |>
  transmute(setting, estimator, t, seeds = n, ate, limit, mean, sd, rmse, rel_rmse = rmse / ate) |>
  mutate(across(where(is.double), \(x) signif(x, 6))) |>
  write_csv(file.path(fig, "rental_summary.csv"))

# ------------------------------------------------------------------ N = 5000
est <- c("DQ", "Naive", "TSRI-1", "TSRI-2", "OPE (LSTD)", "OPE (TD)")
pal <- setNames(scales::hue_pal()(6), est)

boxplot <- function(s, ylim) {
  ate <- 100 * truth$ate[truth$setting == s]
  runs |>
    filter(setting == s) |> filter(t == max(t)) |>
    mutate(estimator = factor(estimator, est)) |>
    ggplot(aes(estimator, 100 * estimate, color = estimator, fill = estimator)) +
    geom_boxplot(alpha = 0.2, outlier.alpha = 0.4) +
    geom_hline(yintercept = ate, linetype = "dashed") +
    geom_point(aes(y = 100 * limit), filter(limits, setting == s) |> mutate(estimator = factor(estimator, est)),
               shape = 23, size = 3, color = "black", alpha = 0.7) +
    scale_color_manual(values = pal, guide = "none") + scale_fill_manual(values = pal, guide = "none") +
    coord_cartesian(ylim = ylim) + labs(x = NULL, y = "Estimated ATE (%)") + theme_minimal()
}

curve <- function(s, ylim) {
  curves |>
    filter(setting == s, t >= rate) |>
    mutate(estimator = factor(estimator, est)) |>
    ggplot(aes(t / rate, rmse / ate, color = estimator, fill = estimator)) +
    geom_ribbon(aes(ymin = pmax(rmse - 2 * se, 1e-9) / ate, ymax = (rmse + 2 * se) / ate), alpha = 0.1, color = NA) +
    geom_line() + scale_x_log10() + scale_y_log10() + coord_cartesian(ylim = ylim) +
    scale_color_manual(values = pal) + scale_fill_manual(values = pal) +
    labs(x = "Time", y = "Rel. RMSE", color = NULL, fill = NULL) + theme_minimal()
}

ggsave(file.path(fig, "synthetic-distributions.pdf"), boxplot("main", c(1.5, 2)), width = 4.6, height = 3.6)
ggsave(file.path(fig, "synthetic.pdf"), curve("main", c(0.008, 10)), width = 5.4, height = 3.9)
ggsave(file.path(fig, "synthetic-high-lambda-boxplot.jpg"), boxplot("high_lambda", c(0, 1.7)), width = 4.8, height = 3.6, dpi = 300)
ggsave(file.path(fig, "synthetic-high-lambda-curve.jpg"), curve("high_lambda", c(0.01, 10)), width = 5.4, height = 3.8, dpi = 300)

# ------------------------------------------------------------------ small N
small <- c(Naive = "red", `OPE (LSTD)` = "darkgreen", DQ = "blue")

rmse_panels <- function(ss, facet, label) {
  tr <- truth |> filter(setting %in% ss) |> mutate(panel = facet)
  curves |>
    filter(setting %in% ss, t > 10) |>
    inner_join(select(tr, setting, panel, naive, dq), by = "setting") |>
    ggplot(aes(t, rmse, color = estimator, fill = estimator)) +
    geom_ribbon(aes(ymin = pmax(rmse - 2 * se, 1e-9), ymax = rmse + 2 * se), alpha = 0.1, color = NA) +
    geom_line(alpha = 0.8) +
    geom_hline(aes(yintercept = abs(naive - ate)), tr, linetype = "dashed", color = "red", alpha = 0.5) +
    geom_hline(aes(yintercept = abs(dq - ate)), tr, linetype = "dashed", color = "blue", alpha = 0.5) +
    facet_grid(~panel, labeller = as_labeller(\(x) paste0(label, x))) +
    scale_x_log10() + scale_y_log10() + coord_cartesian(ylim = c(1e-7, 1)) +
    scale_color_manual(values = small) + scale_fill_manual(values = small) +
    labs(x = "t", y = "RMSE", color = NULL, fill = NULL) + theme_bw() + theme(legend.position = "bottom")
}
sel <- function(...) filter(truth, ...)
by_n <- sel(N <= 10, abs(v1 - 0.395) < 1e-9)
by_d <- sel(N == 10)
ggsave(file.path(fig, "small-N.pdf"),
       rmse_panels(by_n$setting, by_n |> pull(N), "N: "), width = 9.5, height = 5.8)
ggsave(file.path(fig, "N-by-delta.pdf"),
       rmse_panels(by_d$setting, round(by_d$delta, 3), "delta: "), width = 9.5, height = 5.8)
