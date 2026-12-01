# stack heatmaps

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(cowplot)
  library(tidyverse)
  library(lme4)
  library(lmerTest)
  library(emmeans)
})

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

get_script_dir <- function() {
  # When this file is run with source(), R stores its path in the calling
  # frame's "ofile" field.
  frame_files <- vapply(
    sys.frames(),
    function(frame) {
      if (!is.null(frame$ofile)) as.character(frame$ofile) else NA_character_
    },
    character(1)
  )
  frame_files <- frame_files[!is.na(frame_files) & nzchar(frame_files)]
  if (length(frame_files) > 0L) {
    return(dirname(normalizePath(frame_files[[length(frame_files)]])))
  }

  # When this file is run with Rscript, its path is supplied as --file=...
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]))))
  }

  # Interactive fallback when no source or Rscript path is available.
  normalizePath(getwd())
}

SCRIPT_DIR <- get_script_dir()

PLOT_CONFIG <- list(
  output = file.path(SCRIPT_DIR, "figures", "fig5_gpt2_base_finetuned.pdf"),
  figscale = 1,
  dpi = 300
)
TEXT_SCALE = 1
MODEL_CONFIGS <- list(
  "Pretrained GPT 2 (S)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_small_nothing.csv"
  ),
  "Finetuned GPT 2 (S)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_finetune_lr2e-05_finalscored_nothing.csv"
  )
)

PATTERN_ORDER <- c("sing_control", "plu_control", "random")
PATTERN_TITLES <- c(
  sing_control = "Singular\n baseline",
  plu_control = "Plural\n baseline",
  random = "Random\n plurality"
)

resolve_path <- function(path) {
  path <- path.expand(path)
  if (!grepl("^(/|[A-Za-z]:[/\\\\])", path)) {
    path <- file.path(SCRIPT_DIR, path)
  }
  normalizePath(path, mustWork = FALSE)
}

apply_default_filter <- function(df) {
  if (all(c("delete", "covlen") %in% names(df))) {
    df <- df[
      !is.na(df$delete) & !is.na(df$covlen) &
        df$delete == 0 & df$covlen == 1,
      ,
      drop = FALSE
    ]
  } else if (all(c("qwen_delete", "qwen_covlen") %in% names(df))) {
    df <- df[
      !is.na(df$qwen_delete) & !is.na(df$qwen_covlen) &
        df$qwen_delete != 1 & df$qwen_covlen == 1,
      ,
      drop = FALSE
    ]
  } else if (all(c("gemma_delete", "gemma_covlen") %in% names(df))) {
    df <- df[
      !is.na(df$gemma_delete) & !is.na(df$gemma_covlen) &
        df$gemma_delete == 0 & df$gemma_covlen == 2,
      ,
      drop = FALSE
    ]
  } else if ("delete_for_tokenization" %in% names(df)) {
    df <- df[
      !is.na(df$delete_for_tokenization) &
        df$delete_for_tokenization != 1,
      ,
      drop = FALSE
    ]
  }
  df
}

load_accuracy_data <- function(csv_path, model_name) {
  df <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
  df <- apply_default_filter(df)

  if (all(c("accuracy", "position") %in% names(df))) {
    # Human participant data already contains trial-level accuracy and uses
    # "position" for the critical verb position.
    df$accurate <- as.numeric(df$accuracy)
    df$critical_vb_pos <- df$position
  } else if (all(c("correct_surprisal", "incorrect_surprisal",
                   "critical_vb_pos") %in% names(df))) {
    # Model accuracy is whether the grammatical continuation has lower
    # surprisal than the ungrammatical continuation.
    df$accurate <- as.numeric(
      df$correct_surprisal < df$incorrect_surprisal
    )
  } else {
    stop(
      "Unsupported columns in ", csv_path,
      ". Expected either accuracy + position (human data) or ",
      "correct_surprisal + incorrect_surprisal + critical_vb_pos ",
      "(model data)."
    )
  }

  summary <- aggregate(
    accurate ~ pattern + critical_vb_pos + depth,
    data = df[df$pattern %in% PATTERN_ORDER, , drop = FALSE],
    FUN = mean
  )
  names(summary)[names(summary) == "accurate"] <- "accuracy"
  summary$model <- model_name
  summary
}

load_all_data <- function(model_configs) {
  rows <- vector("list", length(model_configs))

  for (index in seq_along(model_configs)) {
    model_name <- names(model_configs)[[index]]
    config <- model_configs[[model_name]]

    if (is.null(config$nothing_csv) || !nzchar(config$nothing_csv)) {
      stop("Missing nothing_csv for MODEL_CONFIGS entry: ", model_name)
    }

    csv_path <- resolve_path(config$nothing_csv)
    if (!file.exists(csv_path)) {
      stop(
        "CSV file for ", model_name, " does not exist: ", csv_path,
        call. = FALSE
      )
    }

    rows[[index]] <- load_accuracy_data(csv_path, model_name)
  }

  data <- do.call(rbind, rows)
  rownames(data) <- NULL
  data
}

prepare_plot_data <- function(data, model_names) {
  verb_levels <- sort(unique(as.integer(data$critical_vb_pos)))
  depth_levels <- sort(unique(as.integer(data$depth)))

  data$model <- factor(data$model, levels = model_names)
  data$pattern <- factor(data$pattern, levels = PATTERN_ORDER)

  # Discrete-level order reproduces the Python plot: verb positions decrease
  # from left to right, and smaller depths appear at the top.
  data$verb_position <- factor(
    as.integer(data$critical_vb_pos),
    levels = rev(verb_levels)
  )
#  data$preamble_nps <- factor(
#    as.integer(data$depth) + 1L,
#    levels = rev(depth_levels + 1L)
#  )
  data$preamble_nps <- factor(
    as.integer(data$depth),
    levels = rev(depth_levels)
  )
  data
}

# Approximate matplotlib's sampled Greys + YlOrRd colormap. Accuracy 0.5 is
# where the palette changes from gray to yellow-orange-red.
n <- 128
gray_colors <- colorRampPalette(c("#252525","#525252","#636363","#969696"))(n)
warm_colors <- colorRampPalette(c("#ffffb2","#fed976","#feb24c","#fd8d3c","#fc4e2a","#de2d26","#a50f15"))(n)

ACCURACY_COLORS <- c(gray_colors, warm_colors)

ACCURACY_VALUES <- c(
  seq(0, 0.5, length.out = n),
  seq(0.5, 1, length.out = n)
)

make_model_plot <- function(data, model_name) {
  model_data <- data[data$model == model_name, , drop = FALSE]

  ggplot(model_data, aes(x = verb_position, y = preamble_nps, fill = accuracy)) +
    geom_tile() +
    facet_wrap(
      vars(pattern),
      nrow = 1,
      drop = FALSE,
      labeller = labeller(pattern = PATTERN_TITLES)
    ) +
    scale_fill_gradientn(
      colours = ACCURACY_COLORS,
      values = ACCURACY_VALUES,
      limits = c(0, 1),
      breaks = c(0, 0.25, 0.5, 0.75, 1),
      labels = c("0.00", "0.25", "0.50", "0.75", "1.00"),
      na.value = "white",
      name = "Accuracy"
    ) +
    scale_x_discrete(drop = FALSE) +
    scale_y_discrete(drop = FALSE) +
    coord_fixed() +
    labs(
      title = model_name,
      x = NULL,
      y = NULL
    ) +
    theme_classic(base_size = 6 * TEXT_SCALE) +
    theme(
      panel.border = element_rect(
        colour = "black",
        fill = NA,
        linewidth = 0.7
      ),
      axis.line = element_blank(),
      axis.ticks = element_line(linewidth = 0.5),
      axis.text = element_text(size = 4 * TEXT_SCALE, colour = "black"),
      plot.title = element_text(
        size = 6 * TEXT_SCALE,
        hjust = 0,
        margin = margin(b = 1)
      ),
      strip.background = element_blank(),
      strip.text.x = element_blank(),
      panel.spacing.x = unit(12, "pt"),
      legend.position = "bottom",
      legend.title = element_text(size = 5 * TEXT_SCALE),
      legend.text = element_text(size = 5 * TEXT_SCALE),
      plot.margin = margin(t = 10, r = 2, b = 2, l = 2)
    ) +
    guides(
      fill = guide_colourbar(
        title.position = "top",
        title.hjust = 0.5,
        barheight = unit(0.3, "cm"),
        barwidth = unit(3, "cm"),
        ticks = TRUE,
        frame.colour = "black"
      )
    )
}

make_figure <- function(model_configs, output_path, figscale = 1, dpi = 300) {
  if (length(model_configs) == 0L) {
    stop("MODEL_CONFIGS must contain at least one model.")
  }
  if (length(model_configs) != 2L) {
    stop(
      "This two-row, one-column layout requires exactly 2 MODEL_CONFIGS entries; found ",
      length(model_configs), "."
    )
  }

  data <- load_all_data(model_configs)
  data <- prepare_plot_data(data, names(model_configs))
  model_names <- names(model_configs)
  model_plots <- lapply(
    model_names,
    function(model_name) make_model_plot(data, model_name)
  )

  shared_legend <- get_legend(
    model_plots[[1]] +
      theme(
        legend.position = "bottom",
        legend.direction = "horizontal"
      )
  )

  panels <- wrap_plots(
    model_plots,
    nrow = 2,
    byrow = TRUE,
    guides = "collect",
    axes = "collect",
    axis_titles = "collect"
  ) &
    theme(
      legend.position = "none"
    )

  # Place the x-axis title and legend side by side on the same horizontal line.
  footer_y <- 0.18
  figure <- ggdraw() +
    draw_plot(panels, x = 0.045, y = 0.22, width = 0.955, height = 0.72) +
    draw_label(
      PATTERN_TITLES[["sing_control"]],
      x = 0.25,
      y = 0.98,
      vjust = 1,
      size = 6.5  * TEXT_SCALE,
      fontface = "bold",
      lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["plu_control"]],
      x = 0.54,
      y = 0.98,
      vjust = 1,
      size = 6.5 * TEXT_SCALE,
      fontface = "bold",
      lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["random"]],
      x = 0.83,
      y = 0.98,
      vjust = 1,
      size = 6.5 * TEXT_SCALE,
      fontface = "bold",
      lineheight = 0.95
    ) +
    draw_label(
      "Evaluation Depth",
      x = 0.27,
      y = footer_y,
      size = 7 * TEXT_SCALE
    ) +
    draw_grob(
      shared_legend,
      x = 0.50,
      y = footer_y - 0.07,
      width = 0.45,
      height = 0.14
    ) +
    draw_label(
      "Total Depth",
      x = 0.04,
      y = 0.65,
      angle = 90,
      size =  7 * TEXT_SCALE
    )

  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
  ggsave(
    filename = output_path,
    plot = figure,
    width = 80 * figscale,
    height = 80 * figscale,
    units = "mm",
    dpi = dpi,
    bg = "white"
  )
  invisible(output_path)
}

output_path <- resolve_path(PLOT_CONFIG$output)
make_figure(
  model_configs = MODEL_CONFIGS,
  output_path = output_path,
  figscale = as.numeric(PLOT_CONFIG$figscale),
  dpi = as.integer(PLOT_CONFIG$dpi)
)
message("Wrote figure to ", output_path)

# ------ Statistical analysis -------
df_pre <- read_csv("../3_subject_verb_agreement/llm_data/gpt2_small_nothing.csv")
df_fin <- read_csv("../3_subject_verb_agreement/llm_data/gpt2_finetune_lr2e-05_finalscored_nothing.csv")
preprocess <- function(df){
  df <- df |> 
    mutate(accurate=ifelse(correct_surprisal<incorrect_surprisal,1,0)) |> 
    select(topic, depth, pattern, critical_vb_pos, model_name,accurate)
  return(df)
}
df_pre_clean <- preprocess(df_pre)
df_fin_clean <- preprocess(df_fin)
df_model <- rbind(df_pre_clean,df_fin_clean)

m <- glmer(accurate ~ model_name * pattern * depth * critical_vb_pos + (1|topic), 
           data = df_model, family=binomial(link="logit"))
emm <- emmeans(m, ~ model_name | pattern + depth + critical_vb_pos)
pairs(emm)

df_compare <- df_model |> 
  filter(depth >= 6, pattern=="random") |> 
  group_by(model_name, depth, critical_vb_pos) |> 
  summarise(accuracy = mean(accurate))

df_compare_meta <- df_compare |> 
  group_by(model_name) |> 
  summarise(mean=mean(accuracy),
            ci_low=boot_ci(accuracy)$ci_lower,
            ci_up=boot_ci(accuracy)$ci_upper)
