# stack heatmaps

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(cowplot)
})

# Run this script from organized/viz_stats.
FIGURE_WIDTH_MM <- 175
FIGURE_HEIGHT_MM <- 230
FIGURE_DPI <- 300
TEXT_SCALE <- 1.5
OUTPUT_FILE <- "figures/fig4c_agreement_panel_nothing_test.pdf"
FILTERED_DATA_DIR <- "processed_dataset/agreement"
FILTER_DATA_MARKER <- "_noprompt"

MODEL_CONFIGS <- list(
  "Human" = list(
    nothing_csv = "../3_subject_verb_agreement/human_experiment/data/3day_cleaned_accuracy_threshold.csv"
    #shot_csv = "../3_subject_verb_agreement/human_experiment/data/3day_cleaned_accuracy_threshold.csv"
  ),
  "GPT 2 (S)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_small_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gpt2_small_8shot.csv"
  ),
  "GPT 2 (M)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_medium_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gpt2_medium_8shot.csv"
  ),
  "GPT 2 (L)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_large_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gpt2_large_8shot.csv"
  ),
  "GPT 2 (XL)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gpt2_xl_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gpt2_xl_8shot.csv"  
  ),
  "Llama 2 (13B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/llama2-13b_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/llama2-13b_scored_8shot.csv"
  ),
    "Llama 2 (70B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/llama2-70b_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/llama2-70b_scored_8shot.csv"
  ),
  "Llama 3 (8B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/llama3-8b_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/llama3-8b_scored_8shot.csv"
  ),
  "Llama 3 (70B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/llama3-70b_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/llama3-70b_scored_8shot.csv"
  ),
  "OLMo 2 (32B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/olmo2_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/olmo2_scored_8shot.csv"
  ),
  "Qwen 3.5 (9B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/qwen_nothing_scored.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/qwen_8shotNoMeta_scored.csv"
  ),
  "GPT OSS (20B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gptoss_oss_scored_nothing.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gptoss_oss_scored_8shot.csv"
  ),
  "Gemma 3 (27B)" = list(
    nothing_csv = "../3_subject_verb_agreement/llm_data/gemma3_nothing_scored.csv"
    #shot_csv = "../3_subject_verb_agreement/llm_data/gemm3_8shotNoMeta_scored.csv"
  )
)

PATTERN_ORDER <- c("sing_control", "plu_control", "random")
PATTERN_TITLES <- c(
  sing_control = "Singular\n baseline",
  plu_control = "Plural\n baseline",
  random = "Random\n plurality"
)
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

load_accuracy_data <- function(csv_path, model_name, filtered_data_dir) {
  df <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
  df <- apply_default_filter(df)
  
  filtered_filename <- paste0(
    gsub("[^a-z0-9]+", "", tolower(model_name)),
    paste0(FILTER_DATA_MARKER,"_filtered.csv")
  )
  write.csv(
    df,
    file.path(filtered_data_dir, filtered_filename),
    row.names = FALSE
  )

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

load_all_data <- function(model_configs, filtered_data_dir) {
  rows <- vector("list", length(model_configs))
  dir.create(filtered_data_dir, recursive = TRUE, showWarnings = FALSE)

  for (index in seq_along(model_configs)) {
    model_name <- names(model_configs)[[index]]
    config <- model_configs[[model_name]]

    if (is.null(config$nothing_csv) || !nzchar(config$nothing_csv)) {
      stop("Missing nothing_csv for MODEL_CONFIGS entry: ", model_name)
    }

    csv_path <- config$nothing_csv
    if (!file.exists(csv_path)) {
      stop(
        "CSV file for ", model_name, " does not exist: ", csv_path,
        call. = FALSE
      )
    }

    rows[[index]] <- load_accuracy_data(
      csv_path,
      model_name,
      filtered_data_dir
    )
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
      legend.title = element_text(size = 6 * TEXT_SCALE),
      legend.text = element_text(size = 6 * TEXT_SCALE),
      plot.margin = margin(t = 10, r = 2, b = 2, l = 2)
    ) +
    guides(
      fill = guide_colourbar(
        title.position = "top",
        title.hjust = 0.5,
        barheight = unit(0.6, "cm"),
        barwidth = unit(5, "cm"),
        ticks = TRUE,
        frame.colour = "black"
      )
    )
}

# -------------------------------------------------------------------------


make_figure <- function(model_configs, output_path, filtered_data_dir,
                        width_mm, height_mm, dpi) {
  if (length(model_configs) == 0L) {
    stop("MODEL_CONFIGS must contain at least one model.")
  }
  if (length(model_configs) != 13L) {
    stop(
      "This two-column layout requires exactly 13 MODEL_CONFIGS entries; found ",
      length(model_configs), "."
    )
  }

  data <- load_all_data(model_configs, filtered_data_dir)
  data <- prepare_plot_data(data, names(model_configs))
  model_names <- names(model_configs)
  model_plots <- lapply(
    model_names,
    function(model_name) make_model_plot(data, model_name)
  )

  # Fill the grid by rows so that the first seven models run down the left
  # column, the remaining six run down the right column, and the guide occupies
  # row 7 of the right column.
  grid_items <- vector("list", 14L)
  for (row_index in seq_len(7L)) {
    grid_items[[2L * row_index - 1L]] <- model_plots[[row_index]]
    right_model_index <- row_index + 7L
    grid_items[[2L * row_index]] <- if (right_model_index <= length(model_plots)) {
      model_plots[[right_model_index]]
    } else {
      guide_area()
    }
  }

  figure <- wrap_plots(
    grid_items,
    ncol = 2,
    byrow = TRUE,
    guides = "collect",
    axes = "collect",
    axis_titles = "collect"
  ) &
    theme(
      legend.position = "bottom",
      legend.box.margin = margin(8, 8, 8, 8)
    )

  # Shared pattern headings and axis titles keep the dense layout readable.
  figure <- ggdraw() +
    draw_plot(figure, x = 0.035, y = 0.035, width = 0.965, height = 0.935) +
    draw_label(
      PATTERN_TITLES[["sing_control"]],
      x = 0.152, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["plu_control"]],
      x = 0.287, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["random"]],
      x = 0.422, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["sing_control"]],
      x = 0.620, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["plu_control"]],
      x = 0.755, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      PATTERN_TITLES[["random"]],
      x = 0.890, y = 0.995,
      vjust = 1, size = 6.5 * TEXT_SCALE, fontface = "bold", lineheight = 0.95
    ) +
    draw_label(
      "Evaluation Depth",
      x = 0.52,
      y = 0.03,
      size = 8 * TEXT_SCALE,
      fontface = "bold"
    ) +
    draw_label(
      "Total Depth",
      x = 0.015,
      y = 0.52,
      angle = 90,
      size = 8 * TEXT_SCALE,
      fontface = "bold"
    )

  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
  ggsave(
    filename = output_path,
    plot = figure,
    width = width_mm,
    height = height_mm,
    units = "mm",
    device = "pdf",
    dpi = dpi,
    bg = "white"
  )
  invisible(output_path)
}

make_figure(
  model_configs = MODEL_CONFIGS,
  output_path = OUTPUT_FILE,
  filtered_data_dir = FILTERED_DATA_DIR,
  width_mm = FIGURE_WIDTH_MM,
  height_mm = FIGURE_HEIGHT_MM,
  dpi = FIGURE_DPI
)
message("Wrote figure to ", OUTPUT_FILE)
message("Wrote filtered data to ", FILTERED_DATA_DIR)
