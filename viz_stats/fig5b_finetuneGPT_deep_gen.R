library(tidyverse)
library(ggplot2)
library(lmerTest)
library(lme4)
library(emmeans)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

get_script_dir <- function() {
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

  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]))))
  }

  normalizePath(getwd())
}

SCRIPT_DIR <- get_script_dir()
OUTPUT_PATH <- file.path(
  SCRIPT_DIR,
  "figures",
  "fig5b_finetune-pretrain-gpt2-deep-gen.pdf"
)

bootstrap_ci <- function(x, n_boot = 2000, ci = 0.95) {
  x <- as.numeric(x)
  x <- x[is.finite(x)]

  if (length(x) == 0L) {
    return(c(NA_real_, NA_real_))
  }

  boot_stats <- replicate(
    n_boot,
    mean(sample(x, length(x), replace = TRUE))
  )
  alpha <- (1 - ci) / 2
  unname(quantile(
    boot_stats,
    c(alpha, 1 - alpha),
    na.rm = TRUE
  ))
}

# ----- Deep generation -----
df1 <- read.csv("../0_summary_dataset/claude_deep_ftgpt2_7shotreasoning_noinstruction_0.1.csv")
df1$temperature <- "T (0.1)"
df1$modeltype <- 'Finetuned GPT 2 (S)'
df2 <- read.csv("../0_summary_dataset/claude_deep_ftgpt2_7shotreasoning_noinstruction_1.0.csv")
df2$temperature <- "T (1.0)"  
df2$modeltype <- 'Finetuned GPT 2 (S)'
df3 <- read.csv("../0_summary_dataset/claude_deep_gpt2_7shotreasoning_noinstruction_0.1.csv")
df3$temperature <- "T (0.1)"  
df3$modeltype <- "Pretrained GPT 2 (S)"
df4 <- read.csv("../0_summary_dataset/claude_deep_gpt2_7shotreasoning_noinstruction_1.0.csv")
df4$temperature <- "T (1.0)"
df4$modeltype <- "Pretrained GPT 2 (S)"

## T = 0.1 or 1.0
df <- rbind(df1,df3)
df_summ <- df %>% 
  mutate(
    Model = modeltype,
    prediction_new = case_when(
      tolower(trimws(as.character(prediction_new))) == "true" ~ 1,
      tolower(trimws(as.character(prediction_new))) == "false" ~ 0,
      TRUE ~ NA_real_
    )
  ) %>%
  group_by(Condition, Model) %>% 
  summarise(
    acc_rate = mean(prediction_new, na.rm = TRUE),
    ci_low = bootstrap_ci(prediction_new)[1],
    ci_high = bootstrap_ci(prediction_new)[2],
    .groups = "drop"
  ) |> 
  mutate(Model=factor(Model, levels=c("Pretrained GPT 2 (S)","Finetuned GPT 2 (S)")))

df_summ_point <- df |> 
  mutate(
    Model = modeltype,
    prediction_new = case_when(
      tolower(trimws(as.character(prediction_new))) == "true" ~ 1,
      tolower(trimws(as.character(prediction_new))) == "false" ~ 0,
      TRUE ~ NA_real_
    )
  ) %>%
  group_by(Condition, Model, Seed) %>% 
  summarise(
    acc_rate = mean(prediction_new, na.rm = TRUE)
  ) |> 
  mutate(Model=factor(Model, levels=c("Pretrained GPT 2 (S)","Finetuned GPT 2 (S)")))

ggplot()+
  geom_point(aes(x=Condition, y=acc_rate, color=Model),
             data=df_summ_point,alpha=0.7, size=0.9,
             position=position_jitterdodge(jitter.width = 0.05,dodge.width = 0.8)) +
  geom_bar(aes(x=Condition,y=acc_rate,fill=Model),
           data=df_summ, stat="identity", 
           width=0.55, color="black", alpha=0.35, linewidth = 0.2,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Condition,ymin=ci_low,ymax=ci_high,group=Model),
                data=df_summ, width=0, linewidth = 0.2,
                position=position_dodge(width=0.8)) +
  labs(title="",
  y="Accuracy",x="Embedding depth") +
  scale_fill_manual(values=c("#d01c8b","#2c7bb6")) +
  scale_color_manual(values=c("#d01c8b","#2c7bb6")) +
  theme_nhb() +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  guides(color = guide_legend(nrow = 1, byrow=TRUE)) + 
  theme(
    axis.text.x = element_text(
      size = 6,
      margin = margin(t = 4)
    ),
    axis.text.y = element_text(size = 6),
    axis.title.y = element_text(
      size = 7,
      margin = margin(r = 6)),
    axis.title.x = element_text(
      size= 7,
      margin = margin(t = 6)),
    plot.margin = margin(
      t = 3,
      r = 4,
      b = 5,
      l = 2,
      unit = "pt"
    ),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 6),
    legend.key.size = unit(0.30, "cm"),
    legend.key.spacing = unit(2,"mm"),
    legend.title=element_blank())

dir.create(dirname(OUTPUT_PATH), recursive = TRUE, showWarnings = FALSE)
ggsave(
  filename = OUTPUT_PATH,
  device = "pdf",
  width = 80,
  height = 60,
  unit="mm",
  dpi = 300,
  bg = "white"
)
message("Wrote figure to ", normalizePath(OUTPUT_PATH))


### statistical analysis
df_model <- df |> 
  select(Condition,prediction_new,modeltype) |> 
  mutate(accurate=ifelse(prediction_new=="True",1,0),
         Condition=as.numeric(Condition),
         modeltype=factor(modeltype,levels=c("Pretrained GPT 2 (S)","Finetuned GPT 2 (S)")))

m <- glm(accurate~modeltype * Condition, data=df_model, family=binomial(link="logit"))
emm <- emmeans(m, ~ modeltype|Condition)
pairs(emm, adjust="tukey")
summary(m)
