# Accuracy is TRUE / all completions, including missing judgments in the total.
# Bars and pointwise 95% t intervals summarize ten independent theme-bin accuracies.
library(ggplot2)
library(tidyverse)
source_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
script_arg <- grep('^--file=', commandArgs(FALSE), value = TRUE)
if (!is.null(source_file)) {
  analysis_dir <- dirname(normalizePath(source_file))
} else if (length(script_arg)) {
  analysis_dir <- dirname(normalizePath(sub('^--file=', '', script_arg[1])))
} else {
  candidates <- c('.', 'analysis', '6_AstraFable/analysis')
  found <- candidates[file.exists(file.path(candidates, 'generation_accuracy_scorer_comparison.R'))]
  if (!length(found)) stop('Source this script or run it with Rscript.')
  analysis_dir <- normalizePath(found[1])
}
source(file.path(dirname(dirname(analysis_dir)), 'viz_stats/fig_config.R'))
input_file <- file.path(dirname(analysis_dir), 'results/deep_generation_mainpaper/merged.csv')
output_dir <- file.path(analysis_dir, 'generation_accuracy_scorer_comparison_results')
x <- read.csv(input_file, check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(c('Depth', 'depth', 'model', 'prediction_new', 'gpt6') %in% names(x)))
parse_depth <- function(v) {
  text <- tolower(trimws(as.character(v)))
  missing <- is.na(v) | text %in% c('', 'na', 'nan')
  result <- suppressWarnings(as.numeric(text))
  if (any(!missing & (!is.finite(result) | result < 0 | result != floor(result)))) stop('Invalid depth.')
  result[missing] <- NA_real_
  result
}
upper <- parse_depth(x$Depth)
lower <- parse_depth(x$depth)
if (any(!is.na(upper) & !is.na(lower) & upper != lower)) stop('Depth fields disagree.')
# Human records use lowercase depth; other models use uppercase Depth.
x$Depth <- ifelse(is.na(upper), lower, upper)
if (anyNA(x$Depth) || anyNA(x$model) || any(trimws(x$model) == '')) stop('Missing grouping values.')
# Human records use theme; model records use Theme.
upper_theme <- parse_depth(x$Theme)
lower_theme <- parse_depth(x$theme)
if (any(!is.na(upper_theme) & !is.na(lower_theme) & upper_theme != lower_theme)) {
  stop('Theme fields disagree.')
}
x$theme_id <- ifelse(is.na(upper_theme), lower_theme, upper_theme)
if (anyNA(x$theme_id) || !setequal(unique(x$theme_id), 0:99)) {
  stop('Expected theme IDs 0 through 99.')
}
x$theme_bin <- x$theme_id %/% 10L + 1L
parse_judgment <- function(v) {
  text <- tolower(trimws(as.character(v)))
  missing <- is.na(v) | text %in% c('', 'na', 'nan', 'unknown')
  if (any(!missing & !text %in% c('true', 'false', '1', '0'))) stop('Unexpected judgment.')
  result <- text %in% c('true', '1')
  result[missing] <- NA
  result
}
scorers <- c('Claude Sonnet 4' = 'prediction_new', 'GPT 6 Astra' = 'gpt6')
long <- do.call(rbind, lapply(names(scorers), function(s) {
  data.frame(Depth = x$Depth, model = x$model, theme_bin = x$theme_bin, scorer = s, correct = parse_judgment(x[[scorers[[s]]]]))
}))
groups <- split(long, interaction(long$Depth, long$model, long$scorer, drop = TRUE))
accuracy_summary <- do.call(rbind, lapply(groups, function(g) {
  n <- nrow(g)
  k <- sum(g$correct, na.rm = TRUE)
  p <- k / n
  data.frame(Depth = g$Depth[1], model = g$model[1], scorer = g$scorer[1],
             n_true = k, n_false = sum(!g$correct, na.rm = TRUE),
             n_missing = sum(is.na(g$correct)), n_total = n, pooled_accuracy = p)
}))
rownames(accuracy_summary) <- NULL
accuracy_summary <- accuracy_summary[order(accuracy_summary$scorer, accuracy_summary$Depth, accuracy_summary$model), ]
stopifnot(sum(accuracy_summary$n_total) == 2 * nrow(x),
          all(with(accuracy_summary, n_true + n_false + n_missing == n_total)))
accuracy_summary$scorer <- factor(accuracy_summary$scorer, levels = names(scorers))
bin_groups <- split(long, interaction(long$Depth, long$model, long$scorer,
                                      long$theme_bin, drop = TRUE))
accuracy_by_bin <- do.call(rbind, lapply(bin_groups, function(g) {
  data.frame(Depth = g$Depth[1], model = g$model[1], scorer = g$scorer[1],
             theme_bin = g$theme_bin[1], n_total = nrow(g),
             n_missing = sum(is.na(g$correct)),
             accuracy = sum(g$correct, na.rm = TRUE) / nrow(g))
}))
rownames(accuracy_by_bin) <- NULL
accuracy_by_bin$scorer <- factor(accuracy_by_bin$scorer, levels = names(scorers))
for (i in seq_len(nrow(accuracy_summary))) {
  g <- accuracy_summary[i, ]
  values <- with(accuracy_by_bin, accuracy[Depth == g$Depth & model == g$model & scorer == g$scorer])
  stopifnot(length(values) == 10L, all(is.finite(values)))
  accuracy_summary$accuracy[i] <- mean(values)
  accuracy_summary$n_bins[i] <- length(values)
  accuracy_summary$se[i] <- sd(values) / sqrt(length(values))
  margin <- qt(0.975, df = length(values) - 1) * accuracy_summary$se[i]
  accuracy_summary$ci_lower[i] <- max(0, mean(values) - margin)
  accuracy_summary$ci_upper[i] <- min(1, mean(values) + margin)
}
colors <- c(gemini = "#762a83", gemma3 = "#9970ab", gpt5 = "#ff7f00",
            gptoss = "#fdae61", human = "gray40", qwen3.5 = "#5aae61")
stopifnot(all(unique(x$model) %in% names(colors)))
model_labels <- c(gemini = 'Gemini 3', gemma3 = 'Gemma 3', gpt5 = 'GPT 5',
                  gptoss = 'GPT OSS', human = 'Human', qwen3.5 = 'Qwen 3.5')
model_order <- c('human', 'qwen3.5', 'gptoss', 'gpt5', 'gemma3', 'gemini')
accuracy_summary$model <- factor(accuracy_summary$model, levels = model_order)
accuracy_by_bin$model <- factor(accuracy_by_bin$model, levels = model_order)
dodge <- position_dodge(width = 0.8)
ggplot(accuracy_summary,
  aes(factor(Depth, levels = sort(unique(x$Depth))), accuracy, fill = model)) +
  geom_point(aes(color = model), data = accuracy_by_bin, shape = 21,
             size = 0.35, alpha = 0.95,
             position = position_jitterdodge(jitter.width = 0.1,
                                             dodge.width = 0.8, seed = 42)) +
  geom_col(position = dodge, width = 0.6, alpha = 0.7,
           color = 'black', linewidth = 0.3) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper), position = dodge,
                width = 0, linewidth = 0.3) +
  facet_wrap(~scorer, nrow = 1) +
  scale_fill_manual(values = colors, labels = model_labels, drop = FALSE) +
  scale_color_manual(values = colors, labels = model_labels, drop = FALSE) +
  scale_y_continuous(breaks = c(0, 0.25, 0.5, 0.75, 1),
                     labels = c('0', '0.25', '0.5', '0.75', '1')) +
  labs(x = 'Embedding Depth', y = 'Accuracy', fill = 'Generator') +
  theme_nhb(9) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE), color = 'none') +
  theme(axis.text.x = element_text(size = 9, margin = margin(t = 4)),
        axis.text.y = element_text(size = 9),
        axis.title.y = element_text(size = 9, margin = margin(r = 6)),
        plot.margin = margin(t = 3, r = 4, b = 5, l = 2, unit = 'pt'),
        legend.position = 'top', legend.justification = 'center',
        legend.text = element_text(size = 7.5), legend.key.size = unit(0.35, 'cm'))

ggsave(file.path(dirname(dirname(analysis_dir)), "viz_stats/figures/figs9_incremental_generation_cs4vsastra.pdf"),width=175,height=70,units="mm",dpi=300,device="pdf")


dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(accuracy_by_bin, file.path(output_dir, 'accuracy_by_depth_model_scorer_theme_bin.csv'), row.names = FALSE)
write.csv(data.frame(theme_id = 0:99, theme_bin = rep(1:10, each = 10)),
          file.path(output_dir, 'theme_bin_assignments.csv'), row.names = FALSE)
write.csv(accuracy_summary, file.path(output_dir, 'accuracy_by_depth_model_scorer.csv'), row.names = FALSE)
for (ext in c('png', 'pdf')) {
  ggsave(file.path(output_dir, paste0('accuracy_by_depth_model_scorer.', ext)),
         accuracy_plot, width = 175, height = 70, units = 'mm', dpi = 300)
}
if (interactive()) print(accuracy_plot)
message('Analyzed ', nrow(x), ' completions. Missing judgments by scorer:')
print(aggregate(n_missing ~ scorer, accuracy_summary, sum), row.names = FALSE)
message('Saved results to: ', output_dir)
