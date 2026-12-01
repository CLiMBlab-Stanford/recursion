# Compare scorers on matched deep-synthetic sentences.
# F1 uses TRUE (a correct sentence) as the positive class:
# F1 = 2 TP / (2 TP + FP + FN). Unknown/missing predictions are excluded
# jointly across scorers, so every F1 comparison uses the same items.
# Token error bars are pointwise Student-t 95% CIs for the mean, treating rows
# as independent observations (not prediction intervals or simultaneous CIs).
library(ggplot2)
library(tidyverse)

# Resolve paths for Rscript, source(), or execution from the project directory.
script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
source_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (!is.null(source_file)) {
  project_dir <- dirname(dirname(normalizePath(source_file)))
} else if (length(script_arg)) {
  project_dir <- dirname(dirname(normalizePath(sub("^--file=", "", script_arg[1]))))
} else {
  candidates <- c(".", "..", "6_AstraFable")
  found <- candidates[dir.exists(file.path(candidates, "results/deep_synthetic_gpt6"))]
  if (!length(found)) stop("Run from the repository/project/analysis directory, or source this script.")
  project_dir <- normalizePath(found[1])
}
output_dir <- file.path(project_dir, "analysis/deep_synthetic_comparison_results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

read_scores <- function(folder, score_column) {
  x <- read.csv(file.path(project_dir, "results", folder, "merged.csv"),
                check.names = FALSE, stringsAsFactors = FALSE)
  required <- c("Unnamed: 0", "theme_id", "sentence", "N_RC", "ground_truth",
                "prediction_new", score_column, "model_reasoning_tokens")
  if (!all(required %in% names(x))) stop("Missing columns in ", folder)
  if (anyNA(x[["Unnamed: 0"]]) || anyDuplicated(x[["Unnamed: 0"]])) {
    stop("Missing or duplicated item IDs in ", folder)
  }
  x
}
parse_binary <- function(x, label) {
  x <- tolower(trimws(as.character(x)))
  missing <- is.na(x) | x %in% c("", "na", "nan", "unknown")
  if (any(!missing & !x %in% c("true", "false", "1", "0"))) {
    stop("Unexpected binary label in ", label)
  }
  result <- x %in% c("true", "1")
  result[missing] <- NA
  result
}
# Fable's new run stores prose rather than Boolean values. Prefer the last
# standalone answer line (including corrected outputs); do not take the last
# Boolean word in prose, which can describe a hypothetical alternative.
parse_response <- function(responses) {
  vapply(responses, function(response) {
    if (is.na(response) || tolower(trimws(response)) %in% c("", "na", "unknown")) {
      return(NA)
    }
    clean <- tolower(gsub("[*`_]", "", response))
    lines <- trimws(strsplit(clean, "\n", fixed = TRUE)[[1]])
    pattern <- "^(?:(?:corrected |final )?(?:output|answer|label)\\s*:\\s*)?(true|false)[.!]?$"
    answers <- lines[grepl(pattern, lines, perl = TRUE)]
    if (length(answers)) {
      return(sub(pattern, "\\1", tail(answers, 1), perl = TRUE) == "true")
    }
    labels <- unique(regmatches(clean, gregexpr("\\b(true|false)\\b", clean, perl = TRUE))[[1]])
    if (length(labels) == 1) return(labels == "true")
    stop("Fable response has no unambiguous answer; inspect response: ", response)
  }, logical(1), USE.NAMES = FALSE)
}
gpt <- read_scores("deep_synthetic_gpt6", "gpt6")
fable <- read_scores("deep_synthetic_fable52", "Fable 5.2")
if (!setequal(gpt[["Unnamed: 0"]], fable[["Unnamed: 0"]])) stop("Item sets differ.")
fable <- fable[match(gpt[["Unnamed: 0"]], fable[["Unnamed: 0"]]), ]
for (column in c("theme_id", "sentence", "N_RC", "ground_truth", "prediction_new")) {
  if (!identical(gpt[[column]], fable[[column]])) stop("Matched items disagree in ", column)
}
truth <- parse_binary(gpt$ground_truth, "ground_truth")
if (anyNA(truth)) stop("Ground truth is missing.")
depth <- suppressWarnings(as.numeric(as.character(gpt$N_RC)))
if (any(!is.finite(depth) | depth < 0 | depth != floor(depth))) stop("Invalid N_RC.")
predictions <- data.frame(
  `GPT 6 Astra` = parse_binary(gpt$gpt6, "gpt6"),
  `Fable 5.2` = parse_response(fable[["Fable 5.2"]]),
  `Claude Sonnet 4` = parse_binary(gpt$prediction_new, "prediction_new"),
  check.names = FALSE
)
common <- complete.cases(predictions)
message("F1 uses ", sum(common), " / ", length(common),
        " matched items; jointly excluded: ", sum(!common))
depths <- sort(unique(depth))
f1_summary <- do.call(rbind, lapply(names(predictions), function(scorer) {
  do.call(rbind, lapply(depths, function(d) {
    use <- depth == d & common
    actual <- truth[use]
    predicted <- predictions[[scorer]][use]
    tp <- sum(actual & predicted)
    fp <- sum(!actual & predicted)
    fn <- sum(actual & !predicted)
    tn <- sum(!actual & !predicted)
    denominator <- 2 * tp + fp + fn
    data.frame(scorer, N_RC = d, n_total = sum(depth == d), n_used = sum(use),
               n_excluded = sum(depth == d & !common), TP = tp, FP = fp,
               FN = fn, TN = tn,
               F1 = if (denominator == 0) NA_real_ else 2 * tp / denominator)
  }))
}))

# Fixed bins of ten consecutive theme IDs, shared across models and depths.
theme_id <- suppressWarnings(as.numeric(as.character(gpt$theme_id)))
if (anyNA(theme_id) || !setequal(unique(theme_id), 0:99)) {
  stop("Expected exactly theme IDs 0 through 99 for ten bins of ten IDs.")
}
theme_bin <- theme_id %/% 10 + 1L
f1_by_bin <- do.call(rbind, lapply(names(predictions), function(scorer) {
  do.call(rbind, lapply(depths, function(d) {
    do.call(rbind, lapply(1:10, function(bin) {
      use <- depth == d & theme_bin == bin & common
      actual <- truth[use]
      predicted <- predictions[[scorer]][use]
      tp <- sum(actual & predicted)
      fp <- sum(!actual & predicted)
      fn <- sum(actual & !predicted)
      denominator <- 2 * tp + fp + fn
      data.frame(scorer, N_RC = d, theme_bin = bin,
                 theme_id_min = (bin - 1) * 10, theme_id_max = bin * 10 - 1,
                 n_used = sum(use), TP = tp, FP = fp, FN = fn,
                 F1 = if (denominator == 0) NA_real_ else 2 * tp / denominator)
    }))
  }))
}))
if (anyNA(f1_by_bin$F1)) stop("A theme-bin F1 is undefined; cannot plot ten scores per bar.")
# Bars and pointwise t intervals summarize the ten bin-level F1 scores.
f1_bin_summary <- do.call(rbind, lapply(names(predictions), function(scorer) {
  do.call(rbind, lapply(depths, function(d) {
    values <- f1_by_bin$F1[f1_by_bin$scorer == scorer & f1_by_bin$N_RC == d]
    n_bins <- length(values)
    mean_f1 <- mean(values)
    se <- sd(values) / sqrt(n_bins)
    margin <- qt(0.975, df = n_bins - 1) * se
    data.frame(scorer, N_RC = d, n_bins, mean_f1, se,
               ci_lower = max(0, mean_f1 - margin),
               ci_upper = min(1, mean_f1 + margin))
  }))
}))

token_summary <- do.call(rbind, lapply(c("GPT 6 Astra", "Fable 5.2"), function(scorer) {
  raw <- if (scorer == "GPT 6 Astra") gpt$model_reasoning_tokens else fable$model_reasoning_tokens
  tokens <- suppressWarnings(as.numeric(as.character(raw)))
  missing <- is.na(raw) | tolower(trimws(as.character(raw))) %in% c("", "na", "nan")
  if (any(!missing & (!is.finite(tokens) | tokens < 0))) stop("Invalid token counts: ", scorer)
  do.call(rbind, lapply(depths, function(d) {
    values <- tokens[depth == d & !missing]
    n <- length(values)
    mean_tokens <- if (n > 0) mean(values) else NA_real_
    se <- if (n > 1) sd(values) / sqrt(n) else NA_real_
    margin <- if (n > 1) qt(0.975, df = n - 1) * se else NA_real_
    data.frame(scorer, N_RC = d, n, n_missing = sum(depth == d & missing),
               mean_tokens, se, ci_lower = mean_tokens - margin,
               ci_upper = mean_tokens + margin)
  }))
}))

colors <- c("GPT 6 Astra" = "#0072B2", "Fable 5.2" = "#D55E00", "Claude Sonnet 4" = "#009E73")
#plot_theme <- theme_minimal(base_size = 12) +
#  theme(legend.position = "bottom", panel.grid.minor = element_blank())
#dodge <- position_dodge(width = 0.8)

source(file.path(dirname(project_dir), "viz_stats/fig_config.R"))

ggplot(f1_bin_summary, aes(factor(N_RC), mean_f1)) +
  geom_point(data = f1_by_bin,
             aes(y = F1, color = scorer),
             position = position_jitterdodge(jitter.width = 0.15,
                                             dodge.width = 0.7, seed = 42),
             size = 1, alpha = 0.2) +
  geom_col(aes(color=scorer), fill=NA,
           position = position_dodge(width=0.7), width = 0.6) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper, group=scorer),
                position = position_dodge(width=0.7), width = 0, linewidth = 0.5) +
  theme_nhb(8) +
  scale_color_manual(values = colors) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  labs(x = "Embedding Depth", y = "F1 Score", color = "Scorer") +
  theme(
    axis.text.x = element_text(
      size = 9,
      margin = margin(t = 4)
    ),
    axis.text.y = element_text(size = 8),
    axis.title.y = element_text(
      size = 10,
      margin = margin(r = 6)
    ),
    plot.margin = margin(
      t = 3,
      r = 4,
      b = 5,
      l = 7,
      unit = "pt"
    ),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 8),
    legend.key.size = unit(0.4, "cm"))

ggsave(file.path(dirname(project_dir), "viz_stats/figures/figs9_deep_synthetic_cs4astrafable.pdf"),width=160,height=60,units="mm",dpi=300,device="pdf")


f1_plot
reasoning_plot <- ggplot(token_summary, aes(factor(N_RC), mean_tokens, fill = scorer)) +
  geom_col(position = dodge, width = 0.75, alpha = 0.65) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper),
                position = dodge, width = 0.18) +
  scale_fill_manual(values = colors) +
  labs(x = "RC depth (N_RC)", y = "Mean reasoning tokens", fill = "Scorer",
       caption = "Error bars: pointwise 95% t confidence intervals for the mean; rows assumed independent.") +
  plot_theme

write.csv(f1_by_bin, file.path(output_dir, "f1_by_depth_and_theme_bin.csv"), row.names = FALSE)
write.csv(f1_bin_summary, file.path(output_dir, "f1_bin_summary_by_depth.csv"), row.names = FALSE)

write.csv(f1_summary, file.path(output_dir, "f1_by_depth.csv"), row.names = FALSE)
write.csv(token_summary, file.path(output_dir, "reasoning_tokens_by_depth.csv"), row.names = FALSE)
for (extension in c("png", "pdf")) {
  ggsave(file.path(output_dir, paste0("f1_by_depth.", extension)), f1_plot,
         width = 8, height = 5, dpi = 300)
  ggsave(file.path(output_dir, paste0("reasoning_tokens_by_depth.", extension)), reasoning_plot,
         width = 8, height = 5, dpi = 300)
}
if (interactive()) {
  print(f1_plot)
  print(reasoning_plot)
}
message("Saved plots and summary tables to: ", output_dir)
