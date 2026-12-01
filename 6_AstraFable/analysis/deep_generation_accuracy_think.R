# Generation accuracy = TRUE judgments / all completion rows in each group.
# Bars show mean bin accuracy; pointwise 95% t intervals treat the ten bins as independent.
# Each completion is evaluated separately by Claude Sonnet 4 and GPT 6 Astra.
library(ggplot2)


script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
source_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (!is.null(source_file)) {
  analysis_dir <- dirname(normalizePath(source_file))
} else if (length(script_arg)) {
  analysis_dir <- dirname(normalizePath(sub("^--file=", "", script_arg[1])))
} else {
  candidates <- c(".", "analysis", "6_AstraFable/analysis")
  found <- candidates[file.exists(file.path(candidates, "deep_generation_accuracy_think.R"))]
  if (!length(found)) stop("Source this script or run it using Rscript.")
  analysis_dir <- normalizePath(found[1])
}
source(file.path(dirname(dirname(analysis_dir)), "viz_stats/fig_config.R"))
input_file <- file.path(dirname(analysis_dir), "results/deep_generation_thinking/merged.csv")
output_dir <- file.path(analysis_dir, "deep_generation_accuracy_results")

scores <- read.csv(input_file, check.names = FALSE, stringsAsFactors = FALSE)
# This evaluation export stores theme IDs in Theme.
if (!"theme_id" %in% names(scores) && "Theme" %in% names(scores)) {
  scores$theme_id <- scores$Theme
}
required <- c("theme_id", "Model", "Depth", "prompt", "prediction_new", "gpt6")
if (!all(required %in% names(scores))) stop("Input is missing required columns.")
scores <- scores[scores$prompt %in% c("declarative", "humanexp"), ]
if (!all(c("declarative", "humanexp") %in% scores$prompt)) stop("Both prompt conditions are required.")
scores$Depth <- suppressWarnings(as.numeric(as.character(scores$Depth)))
if (any(!is.finite(scores$Depth) | scores$Depth < 0 | scores$Depth != floor(scores$Depth))) {
  stop("Depth must contain nonnegative integers.")
}
if (anyNA(scores$Model) || any(trimws(scores$Model) == "")) stop("Missing Model.")
# Display names for generating models.
scores$Model[scores$Model == "gpt-5"] <- "GPT 5"
scores$Model[scores$Model == "gemini-3-flash-preview"] <- "Gemini 3"

# Assign sorted theme IDs to ten fixed bins, shared by every group.
theme_ids <- sort(unique(scores$theme_id))
if (anyNA(scores$theme_id) || length(theme_ids) != 100L) {
  stop("Expected 100 nonmissing theme IDs to form ten bins of ten IDs.")
}
scores$theme_bin <- (match(scores$theme_id, theme_ids) - 1L) %/% 10L + 1L

parse_judgment <- function(x) {
  x <- tolower(trimws(as.character(x)))
  missing <- is.na(x) | x %in% c("", "unknown", "na", "nan")
  if (any(!missing & !x %in% c("true", "false", "1", "0"))) stop("Unexpected judgment label.")
  result <- x %in% c("true", "1")
  result[missing] <- NA
  result
}
scorer_columns <- c("Claude Sonnet 4" = "prediction_new", "GPT 6 Astra" = "gpt6")
long <- do.call(rbind, lapply(names(scorer_columns), function(scorer) {
  data.frame(prompt = scores$prompt, Depth = scores$Depth, Model = scores$Model,
             theme_bin = scores$theme_bin, scorer = scorer, correct = parse_judgment(scores[[scorer_columns[[scorer]]]]))
}))
# Missing/unknown judgments remain in the completion denominator, as requested;
# export their counts so they are distinguishable from explicit FALSE judgments.
groups <- split(long, interaction(long$prompt, long$Depth, long$Model, long$scorer, drop = TRUE))
accuracy_summary <- do.call(rbind, lapply(groups, function(x) {
  data.frame(prompt = x$prompt[1], Depth = x$Depth[1], Model = x$Model[1], scorer = x$scorer[1],
             n_true = sum(x$correct, na.rm = TRUE),
             n_false = sum(!x$correct, na.rm = TRUE),
             n_unknown = sum(is.na(x$correct)), n_completions = nrow(x),
             generation_accuracy = sum(x$correct, na.rm = TRUE) / nrow(x))
}))
rownames(accuracy_summary) <- NULL
accuracy_summary <- accuracy_summary[order(accuracy_summary$prompt, accuracy_summary$Depth,
                                           accuracy_summary$Model, accuracy_summary$scorer), ]
stopifnot(all(with(accuracy_summary, n_true + n_false + n_unknown == n_completions)))
accuracy_summary$prompt <- factor(accuracy_summary$prompt, levels = c("declarative", "humanexp"))



accuracy_summary$model_scorer <- paste(accuracy_summary$Model, accuracy_summary$scorer, sep = " | ")
bar_levels <- as.vector(t(outer(c("Gemini 3", "GPT 5"), names(scorer_columns), paste, sep = " | ")))
accuracy_summary$model_scorer <- factor(accuracy_summary$model_scorer, levels = bar_levels)
# Bin averages use the same denominator policy as the bars.
bin_groups <- split(long, interaction(long$prompt, long$Depth, long$Model,
                                      long$scorer, long$theme_bin, drop = TRUE))
accuracy_by_bin <- do.call(rbind, lapply(bin_groups, function(x) {
  data.frame(prompt = x$prompt[1], Depth = x$Depth[1], Model = x$Model[1],
             scorer = x$scorer[1], theme_bin = x$theme_bin[1],
             n_completions = nrow(x), n_unknown = sum(is.na(x$correct)),
             generation_accuracy = sum(x$correct, na.rm = TRUE) / nrow(x))
}))
rownames(accuracy_by_bin) <- NULL
bin_counts <- aggregate(theme_bin ~ prompt + Depth + Model + scorer,
                        accuracy_by_bin, length)
if (any(bin_counts$theme_bin != 10L)) stop("Each bar must have all ten theme bins.")
accuracy_by_bin$prompt <- factor(accuracy_by_bin$prompt, levels = levels(accuracy_summary$prompt))


accuracy_by_bin$model_scorer <- factor(paste(accuracy_by_bin$Model,
                                            accuracy_by_bin$scorer, sep = " | "),
                                      levels = bar_levels)
# Center bars and intervals on the same mean of ten bin accuracies.
# Retain pooled completion accuracy in the exported table for reference.
accuracy_summary$pooled_generation_accuracy <- accuracy_summary$generation_accuracy
for (i in seq_len(nrow(accuracy_summary))) {
  row <- accuracy_summary[i, ]
  values <- accuracy_by_bin$generation_accuracy[
    accuracy_by_bin$prompt == row$prompt & accuracy_by_bin$Depth == row$Depth &
      accuracy_by_bin$Model == row$Model & accuracy_by_bin$scorer == row$scorer]
  n <- length(values)
  stopifnot(n == 10L, all(is.finite(values)))
  mean_accuracy <- mean(values)
  se <- sd(values) / sqrt(n)
  margin <- qt(0.975, df = n - 1) * se
  accuracy_summary$generation_accuracy[i] <- mean_accuracy
  accuracy_summary$n_bins[i] <- n
  accuracy_summary$se[i] <- se
  accuracy_summary$ci_lower[i] <- max(0, mean_accuracy - margin)
  accuracy_summary$ci_upper[i] <- min(1, mean_accuracy + margin)
}
# Two shades per generating model; the legend identifies each scorer explicitly.
colors <- setNames(c("#762a83", "#8c96c6", "#ff7f00", "#E9AB79"), bar_levels)
if (length(bar_levels) != 4L) stop("Update the palette for the number of model/scorer combinations.")

ggplot(accuracy_summary,
       aes(factor(Depth, levels = sort(unique(scores$Depth))),
       generation_accuracy, fill = model_scorer)) +
  geom_point(aes(color=model_scorer),
             data = accuracy_by_bin, shape = 21,
             size = 0.35,alpha = 0.95,
             position = position_jitterdodge(jitter.width = 0.1,
                                             dodge.width = 0.8, seed = 42)) +
  geom_col(position = position_dodge(width = 0.8), 
           width = 0.6, alpha=0.7,
           color="black", linewidth = 0.3) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper),
                position = position_dodge(width = 0.8), width = 0,
                linewidth = 0.3) +
  facet_wrap(~prompt, nrow = 1,
             labeller = as_labeller(c(declarative = "Declarative Prompt",
                                      humanexp = "Prompt in human experiment"))) +
  scale_fill_manual(values = colors, drop = FALSE) +
  scale_color_manual(values = colors, drop = FALSE) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  labs(x = "Embedding Depth", y = "Accuracy",fill="Generator | Annotator") +
  theme_nhb(9) +
  guides(fill = guide_legend(nrow = 1, byrow=TRUE),
         color="none") + 
  theme(
    axis.text.x = element_text(
      size = 9,
      margin = margin(t = 4)
    ),
    axis.text.y = element_text(size = 9),
    axis.title.y = element_text(
      size = 9,
      margin = margin(r = 6)
    ),
    plot.margin = margin(
      t = 3,
      r = 4,
      b = 5,
      l = 2,
      unit = "pt"
    ),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 7.5),
    legend.key.size = unit(0.35, "cm")) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))

ggsave(file.path(dirname(dirname(analysis_dir)), "viz_stats/figures/figs9_thinking_generation_cs4vsastra.pdf"),width=175,height=70,units="mm",dpi=300,device="pdf")


dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(accuracy_by_bin, file.path(output_dir, "generation_accuracy_by_depth_theme_bin.csv"), row.names = FALSE)
write.csv(data.frame(theme_id = theme_ids, theme_bin = rep(1:10, each = 10)),
          file.path(output_dir, "theme_bin_assignments.csv"), row.names = FALSE)
write.csv(accuracy_summary, file.path(output_dir, "generation_accuracy_by_depth.csv"), row.names = FALSE)
for (extension in c("png", "pdf")) {
  ggsave(file.path(output_dir, paste0("generation_accuracy_by_depth.", extension)),
         accuracy_plot, width = 13, height = 5.5, dpi = 300)
}
if (interactive()) print(accuracy_plot)
message("Analyzed ", nrow(scores), " completions using both scorers; unknown judgments: ",
        sum(is.na(long$correct)), ". Outputs: ", output_dir)
