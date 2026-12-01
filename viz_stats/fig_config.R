# fig_config.R
# Source this at the top of every plotting script

library(ggplot2)
library(showtext)


# ── Naming conventions ─────────────────────────────────
shallow_condition_labels <- c(
  "RC_RC_an"="animate- \n animate",
  "RC_RC_inan"="inanimate- \n animate",
  "sub_ext_RC"="subject \n RC",
  "obj_ext_RC"="object \n RC")
shallow_condition_labels_order <- c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate")

pretrained_llm_labels <- c(
  "allenai/OLMo-2-0325-32B" = "OLMo 2 (32B)",
  "gpt2" = "GPT 2 (S)",
  "gpt2-large" = "GPT 2 (L)",
  "gpt2-medium" = "GPT 2 (M)",
  "gpt2-xl" = "GPT 2 (XL)",
  "meta-llama/Llama-2-13b-hf" = "Llama 2 (13B)",
  "meta-llama/Llama-2-70b-hf" = "Llama 2 (70B)",
  "meta-llama/Meta-Llama-3-70B" = "Llama 3 (70B)",
  "meta-llama/Meta-Llama-3-8B" = "Llama 3 (8B)",
  "mistralai/Mixtral-8x7B-v0.1" = "Mixtrall (8x7B)")

pretrained_llm_labels_orders <- c("GPT 2 (S)","GPT 2 (M)","GPT 2 (L)","GPT 2 (XL)",
                                  "Llama 2 (13B)","Llama 2 (70B)","Llama 3 (8B)","Llama 3 (70B)",
                                  "OLMo 2 (32B)","Mixtrall (8x7B)")

pretrained_llm_colors <- c("#9ecae1","#6baed6","#3182bd","#08519c",
                           "#41ab5d","#006d2c","#f768a1","#ae017e",
                           "#fd8d3c","#8c510a")

all_labels_orders <- c("Human","GPT 2 (S)","GPT 2 (M)","GPT 2 (L)","GPT 2 (XL)",
                       "Llama 2 (13B)","Llama 2 (70B)","Llama 3 (8B)","Llama 3 (70B)",
                       "OLMo 2 (32B)","Mixtrall (8x7B)")

all_colors <- c("gray40","#9ecae1","#6baed6","#4292c6","#2171b5",
                           "#fa9fb5","#f768a1","#dd3497","#ae017e",
                           "#cb181d","#662506")


humans_shallow_gen_accuracy <- c(0.872,0.838,0.262,0.199)

frontier_llm_labels <-c(
  "gemini" = "Gemini 3",
  "gemma3 1.0" = "Gemma 3 (T1.0)",
  "gemma3 0.1" = "Gemma 3 (T0.1)",
  "gptoss 1.0" = "GPT OSS (T1.0)",
  "gpt5" = "GPT 5",
  "gptoss 0.1" = "GPT OSS (T0.1)",
  "qwen3.5 0.1" = "Qwen 3.5 (T0.1)",
  "qwen3.5 1.0" = "Qwen 3.5 (T1.0)"
)

frontier_llm_labels_order <-c("Gemini 3","Gemma 3 (T0.1)","Gemma 3 (T1.0)",
                              "GPT 5","GPT OSS (T0.1)","GPT OSS (T1.0)",
                              "Qwen 3.5 (T0.1)","Qwen 3.5 (T1.0)")
frontier_llm_open_proprietary <- c("proprietary","open1","open2","proprietary","open1","open2","open1","open2")
frontier_llm_family <- c("g","g","g","c","c","c","q","q")


# ── Fonts ──────────────────────────────────────────────
font_add("Helvetica", "/System/Library/Fonts/Helvetica.ttc")
showtext_auto()

# ── Theme ──────────────────────────────────────────────
theme_nhb <- function(base_size = 2, base_family = "sans") {
  theme_classic(base_size = base_size, base_family = base_family) %+replace%
    theme(
      axis.text        = element_text(size = base_size, color = "black"),
      axis.title       = element_text(size = base_size + 1, color = "black"),
      axis.ticks       = element_line(linewidth = 0.25),
      axis.line        = element_line(linewidth = 0.25),
      plot.title       = element_text(size = base_size + 1, face = "bold", hjust = 0),
      plot.tag         = element_text(size = base_size + 2, face = "bold"),
      plot.margin      = margin(3, 3, 3, 3, "pt"),
      legend.text      = element_text(size = base_size),
      legend.title     = element_text(size = base_size, face = "bold"),
      legend.key       = element_blank(),
      legend.background = element_blank(),
      strip.text       = element_text(size = base_size, face = "bold"),
      strip.background = element_blank(),
      panel.grid       = element_blank(),
      complete         = TRUE
    )
}

theme_set(theme_nhb())

# ── Palette ────────────────────────────────────────────
nhb_palette <- c(
  "#0072B2", "#E69F00", "#CC79A7",
  "#009E73", "#D55E00", "#56B4E9"
)

options(
  ggplot2.discrete.colour = nhb_palette,
  ggplot2.discrete.fill   = nhb_palette
)

# ── Figure dimensions (mm) ─────────────────────────────
fig_width  <- list(single = 88, half = 120, double = 180)
fig_height <- list(short = 55, medium = 70, tall = 120)

# ── Save helper ────────────────────────────────────────
save_fig <- function(filename, plot = last_plot(),
                     width = fig_width$single,
                     height = fig_height$medium) {
  ggsave(filename, plot = plot,
         width = width, height = height,
         units = "mm", device = "pdf")
}