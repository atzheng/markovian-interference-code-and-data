# Ride-hailing figures: estimates at the final step (box plot) and RMSE over time.
#
# usage: Rscript scripts/plots.R <results_dir> <figures_dir> [n_tune]
#
# <results_dir> holds ate.csv and {dq,ope_lstd_gtd,ope_td,tsri}_B{B}.csv[.gz].  The first n_tune
# (default 10) trajectories are used for tuning and the rest are shown.  Each estimator uses one
# hyperparameter setting for all experiments, minimizing the MSE on the tuning trajectories of
# the experiment with the largest |ATE|.  DQ is fixed at kappa = 0.8, ridge 1e-4, as reported in
# the paper; tuning.csv lists the tuning error of every candidate, including the other ridges.
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(purrr)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
fig <- args[2]
n_tune <- if (length(args) >= 3) as.integer(args[3]) else 10
dir.create(fig, showWarnings = FALSE, recursive = TRUE)
font <- "DejaVu Sans"   # the font of the published figures

settings <- read_csv(file.path(dir, "ate.csv"), col_types = cols(B = "c", .default = "d")) |>
  arrange(desc(ate)) |>
  mutate(setting = factor(sprintf("ATE %+.2f%%", pct), levels = sprintf("ATE %+.2f%%", pct)))
tune_B <- settings$B[which.max(abs(settings$ate))]

td_grid <- with(expand_grid(a = c("0.003", "0.01", "0.03", "0.1", "0.2", "0.3", "0.5"),
                            b = c("0.03", "0.1", "0.3")), sprintf("a%s_b%s", a, b))
dq_grid <- c("1e-06", "0.0001", "0.001", "0.01", "0.1", "1", "10", "100")
fams <- bind_rows(
  tibble(estimator = "Naive", file = "dq", column = "naive"),
  tibble(estimator = "TSRI-1", file = "tsri", column = "tsri_tsri1_b0.1983"),
  tibble(estimator = "TSRI-2", file = "tsri", column = "tsri_tsri2_b0.1983"),
  tibble(estimator = "OPE-LSTD", file = "ope_lstd_gtd", column = "ope_lstd_cf_r1e-08"),
  tibble(estimator = "OPE-GTD", file = "ope_lstd_gtd",
         column = paste0("ope_gqit_cf_a", c("0.001", "0.01", "0.1", "1"))),
  tibble(estimator = "OPE-TD", file = "ope_td", column = paste0("ope_tdit_cf_", td_grid)),
  tibble(estimator = "LSTD-DQ(\u03bb)", file = "dq", column = paste0("lstd_tr0.8_r", dq_grid))
)
dq_column <- "lstd_tr0.8_r0.0001"
est_levels <- c("Naive", "TSRI-1", "TSRI-2", "OPE-LSTD", "OPE-GTD", "OPE-TD", "LSTD-DQ(\u03bb)")
pal <- setNames(scales::hue_pal()(length(est_levels)), est_levels)

long <- pmap_dfr(select(settings, B, ate, setting), function(B, ate, setting) {
  map_dfr(unique(fams$file), function(f) {
    cols <- fams$column[fams$file == f]
    path <- file.path(dir, sprintf("%s_B%s.csv", f, B))
    if (!file.exists(path)) path <- paste0(path, ".gz")
    x <- read_csv(path, show_col_types = FALSE, col_select = all_of(c("env_id", "trial", "steps", cols)))
    chunk <- min(diff(sort(unique(x$steps))))
    x |>
      arrange(trial, env_id) |>
      mutate(traj = match(paste(trial, env_id), unique(paste(trial, env_id))), t = steps + chunk) |>
      pivot_longer(all_of(cols), names_to = "column", values_to = "estimate") |>
      mutate(file = f)
  }) |>
    mutate(setting = setting, ate = ate)
}) |>
  inner_join(fams, by = c("file", "column")) |>
  mutate(estimator = factor(estimator, levels = est_levels))

# ---- tuning
tmax <- max(long$t)
scores <- long |>
  filter(t == tmax, traj <= n_tune) |>
  group_by(setting, estimator, column) |>
  summarise(rel_mse = mean((estimate - ate)^2) / first(ate)^2, .groups = "drop")
picks <- scores |>
  filter(setting == settings$setting[settings$B == tune_B], is.finite(rel_mse),
         estimator != "LSTD-DQ(\u03bb)" | column == dq_column) |>
  group_by(estimator) |> slice_min(rel_mse, n = 1, with_ties = FALSE) |> ungroup()
write_csv(mutate(scores, selected = column %in% picks$column), file.path(fig, "tuning.csv"))

d <- semi_join(long, picks, by = c("estimator", "column")) |> filter(traj > n_tune)
truth <- distinct(settings, setting, ate)

# ---- boxplot of final estimates
final <- filter(d, t == tmax)
# y range is clipped (not filtered, so the boxes use all data); estimators whose median falls
# outside it get an arrow with the median at the panel edge
ylim_box <- c(-27, 27)
off <- final |>
  group_by(setting, estimator) |>
  summarise(med = median(estimate), .groups = "drop") |>
  filter(med < ylim_box[1] | med > ylim_box[2]) |>
  mutate(y = ifelse(med > 0, ylim_box[2] - 1.5, ylim_box[1] + 1.5),
         label = sprintf("%s %.0f", ifelse(med > 0, "\u2191", "\u2193"), med))
p_box <- ggplot(final, aes(estimator, estimate, color = estimator, fill = estimator)) +
  geom_hline(data = truth, aes(yintercept = ate), color = "black", linetype = "dashed", linewidth = 0.5) +
  geom_boxplot(alpha = 0.2, outlier.size = 0.8) +
  stat_summary(fun = mean, geom = "point", shape = 18, size = 2.5) +
  geom_text(data = off, aes(estimator, y, label = label, color = estimator), inherit.aes = FALSE, family = font,
            size = 3.6, fontface = "bold") +
  facet_wrap(~setting, nrow = 1) +
  coord_cartesian(ylim = ylim_box) +
  scale_color_manual(values = pal) + scale_fill_manual(values = pal) +
  labs(x = NULL, y = sprintf("estimate at t = %s", sub("e\\+0?", "e", format(tmax, scientific = TRUE)))) +
  theme_minimal(base_size = 13, base_family = font) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "none")
for (ext in c("png", "pdf"))
  ggsave(file.path(fig, paste0("rideshare-distributions.", ext)), p_box, width = 2.7 * nrow(settings), height = 3.6,
         dpi = 150, bg = "white", device = if (ext == "pdf") cairo_pdf else NULL)

# ---- RMSE (% of |ATE|) vs t with percentile-bootstrap CIs over evaluation trajectories
set.seed(1)
nboot <- 2000
boot_rmse <- function(err) {
  sq <- err^2
  n <- length(sq)
  idx <- matrix(sample.int(n, n * nboot, replace = TRUE), nrow = n)
  b <- sqrt(colMeans(matrix(sq[idx], nrow = n)))
  tibble(rmse = sqrt(mean(sq)), lo = quantile(b, 0.025), hi = quantile(b, 0.975), n = n)
}
rmse <- d |>
  filter(!is.na(estimate)) |>
  group_by(setting, ate, estimator, column, t) |>
  summarise(boot_rmse(estimate - ate), .groups = "drop")
write_csv(select(rmse, -ate), file.path(fig, "rmse_vs_t.csv"))

rmse_plot <- rmse |>
  filter(setting == settings$setting[settings$B == tune_B]) |>
  mutate(across(c(rmse, lo, hi), \(v) 100 * v / abs(ate)))
tbreaks <- c(1e4, 3e4, 1e5, 5e5)
p_rmse <- ggplot(rmse_plot, aes(t, rmse, color = estimator, fill = estimator)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, color = NA) +
  geom_line(linewidth = 0.7) +
  scale_x_log10(breaks = tbreaks, labels = c("1e4", "3e4", "1e5", "5e5")) +
  scale_y_log10(labels = \(x) paste0(format(x, big.mark = ",", scientific = FALSE, trim = TRUE), "%")) +
  facet_wrap(~setting, nrow = 1, scales = "free_y") +
  scale_color_manual(values = pal) + scale_fill_manual(values = pal) +
  labs(x = "steps t", y = "RMSE (% of |ATE|)", color = NULL, fill = NULL) +
  theme_minimal(base_size = 13, base_family = font) +
  theme(legend.position = "right", legend.text = element_text(size = 11),
        legend.key.size = unit(0.45, "cm"))
n_fac <- length(unique(rmse_plot$setting))
for (ext in c("png", "pdf"))
  ggsave(file.path(fig, paste0("ridesharing.", ext)), p_rmse, width = 5.4 * n_fac, height = 3.6,
         dpi = 150, bg = "white", device = if (ext == "pdf") cairo_pdf else NULL)

# ---- summary at the final step
summ <- final |>
  group_by(setting, ate, estimator, column) |>
  summarise(mean = mean(estimate), sd = sd(estimate), rmse = sqrt(mean((estimate - ate)^2)),
            bias_pct = 100 * (mean(estimate) - first(ate)) / abs(first(ate)),
            right_sign = mean(sign(estimate) == sign(ate)), .groups = "drop")
write_csv(summ, file.path(fig, "summary.csv"))
print(as.data.frame(mutate(summ, across(where(is.numeric), \(x) round(x, 2)))), right = FALSE)
