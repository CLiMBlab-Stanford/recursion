# scoring deep synthetic data (main + supplemental)

library(ggplot2)
library(patchwork)
library(tidyverse)
library(lme4)
library(lmerTest)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. supplemental (GPT 4o, GPT5)  -------
## Bar plots
## gpt4o
df_4o <- read_csv("../0_summary_dataset/gpt4o_deep_synthetic_gptoptimizepromt.csv")
df_4o_summ <- df_4o |> 
  group_by(N_RC) |> 
  summarise(f1=f1_score(ground_truth,`gpt-4o_4o_optimize`,TRUE),
            f1_lower=f1_boot_ci(ground_truth,`gpt-4o_4o_optimize`,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,`gpt-4o_4o_optimize`,TRUE)$ci_upper)

df_4o_summ$scorer <- "GPT 4o"

df_4o_summ <- df_4o |> 
  group_by(N_RC) |> 
  summarise(f1=f1_score(ground_truth,`gpt-4o_4o_optimize`,TRUE),
            f1_lower=f1_boot_ci(ground_truth,`gpt-4o_4o_optimize`,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,`gpt-4o_4o_optimize`,TRUE)$ci_upper)


## gpt5
df_5 <- read_csv("../0_summary_dataset/gpt5_deep_synthetic_gptoptimizepromt.csv")
df_5_filtered <- df_5 |> filter(prediction!="Unknown")
df_5_filtered$prediction<- ifelse(df_5_filtered$prediction=="True",TRUE,FALSE)
df_5_summ <- df_5_filtered |> 
  group_by(N_RC) |> 
  summarise(f1=f1_score(ground_truth,prediction,TRUE),
            f1_lower=f1_boot_ci(ground_truth,prediction,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,prediction,TRUE)$ci_upper)

df_5_summ$scorer <- "GPT 5"

df_45 <- rbind(df_4o_summ,df_5_summ)

ggplot(data=df_45) +
  geom_bar(aes(x=N_RC, y=f1, fill=scorer), stat="identity", 
           position=position_dodge(width=0.7), width=0.6) +
  geom_errorbar(aes(x=N_RC, ymin=f1_lower, ymax=f1_upper, group=scorer),
           position=position_dodge(width=0.7), width=0,linewidth = 0.5) +
  theme_nhb(8) +
  labs(x="Recursion Depth",y="F1 Score")+
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(1,2,3,4,5,6,7,8,9,10),
    labels = c("1","2","3","4","5","6","7","8","9","10")
  ) +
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

ggsave("figures/figs_gpt4o5_synthetic_annotation.pdf",width=160,height=60,units="mm",dpi=300,device="pdf")

# ------- 2. main (CS4 4 shot, 7 shot, 7 shot with reasoning) -------

df1 <- read_csv("../0_summary_dataset/claude_deep_synthetic_7shotreasoning.csv")
df1_filtered <- df1 |> filter(!is.na(prediction), prediction!="Unknown")
df1_filtered$prompt <- "7-shot reasoning"

df2 <- read_csv("../0_summary_dataset/claude_deep_synthetic_4shot.csv")
df2_filtered <- df2 |> filter(!is.na(prediction), prediction!="Unknown")
df2_filtered$prompt <- "4-shot"

df3 <- read_csv("../0_summary_dataset/claude_deep_synthetic_7shot.csv")
df3_filtered <- df3 |> filter(!is.na(prediction), prediction!="Unknown")
df3_filtered$prompt <- "7-shot"

df <- rbind(df1_filtered,df2_filtered,df3_filtered)
df$prediction <- ifelse(df$prediction=="True",TRUE,FALSE)

df_cs_summ <- df |> 
  group_by(prompt,N_RC) |> 
  summarise(f1=f1_score(ground_truth,prediction,TRUE),
            f1_lower=f1_boot_ci(ground_truth,prediction,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,prediction,TRUE)$ci_upper)

df_cs_summ <- df_cs_summ |> 
  mutate(prompt=factor(prompt,levels=c("4-shot","7-shot","7-shot reasoning")))

df_cs_summ_nodepth <- df |> 
  group_by(prompt) |> 
  summarise(f1=f1_score(ground_truth,prediction,TRUE),
            f1_lower=f1_boot_ci(ground_truth,prediction,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,prediction,TRUE)$ci_upper)

df_point <- df |> 
  mutate(group=ceiling(theme_id/10)) |> 
  group_by(prompt,N_RC,group) |> 
  summarise(f1=f1_score(ground_truth,prediction,TRUE))


ggplot(data=df_cs_summ) +
  geom_point(data=df_point, aes(x=N_RC, y=f1,group=prompt), 
             alpha=0.1,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width=0.7)) + 
  geom_bar(aes(x=N_RC, y=f1, color=prompt), 
           stat="identity", fill=NA, 
           position=position_dodge(width=0.7), width=0.6) +
  geom_errorbar(aes(x=N_RC, ymin=f1_lower, ymax=f1_upper, group=prompt),
                position=position_dodge(width=0.7), width=0,linewidth = 0.5) +
  theme_nhb(8) +
  labs(x="Embedding Depth",y="F1 Score")+
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(1,2,3,4,5,6,7,8,9,10),
    labels = c("1","2","3","4","5","6","7","8","9","10")
  ) +
  scale_color_manual(values=c("#66c2a4","#238b45","#005824")) +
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

ggsave("figures/fig2e_cs4_synthetic_annotation_new.pdf",width=160,height=60,units="mm",dpi=300,device="pdf")

df_model <- df |> 
  mutate(accurate=ifelse(ground_truth==prediction,1,0),
         N_RC=as.numeric(N_RC),
         theme_id=factor(theme_id),
         prompt=factor(prompt,levels=c("4-shot","7-shot","7-shot reasoning")))

m <- glmer(accurate ~ N_RC * prompt + (1|theme_id),data=df_model,family=binomial(link="logit"))
summary(m)

# ------- 3. supplemental (CS4's performance on the three categories) -------
df_true <- df |> 
  filter(condition=="correct") |> 
  group_by(N_RC,condition,prompt) |> 
  summarise(f1=f1_score(ground_truth,prediction,TRUE),
            f1_lower=f1_boot_ci(ground_truth,prediction,TRUE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,prediction,TRUE)$ci_upper)

df_false <- df3_filtered |> 
  filter(condition!="correct") |> 
  mutate(prediction=ifelse(prediction=="True",TRUE,FALSE)) |> 
  group_by(N_RC,condition) |> 
  summarise(f1=f1_score(ground_truth,prediction,FALSE),
            f1_lower=f1_boot_ci(ground_truth,prediction,FALSE)$ci_lower,
            f1_upper=f1_boot_ci(ground_truth,prediction,FALSE)$ci_upper)

df3_by_condition <- rbind(df_true, df_false) |> 
  mutate(condition=case_when(condition=="correct"~"True",
                             condition=="vp_drop"~"Miss a verb",
                             condition=="semantic_swap"~"Incoherent Semantics"),
         condition=factor(condition,levels=c("True","Miss a verb","Incoherent Semantics")))



ggplot(data=df3_by_condition) +
  geom_bar(aes(x=N_RC, y=f1, fill=condition), stat="identity", 
           position=position_dodge(width=0.7), width=0.6) +
  geom_errorbar(aes(x=N_RC, ymin=f1_lower, ymax=f1_upper, group=condition),
                position=position_dodge(width=0.7), width=0,linewidth = 0.5) +
  theme_nhb(8) +
  labs(x="Recursion Depth",y="F1 Score")+
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(1,2,3,4,5,6,7,8,9,10),
    labels = c("1","2","3","4","5","6","7","8","9","10")
  ) +
  scale_fill_manual(values=c("#66c2a5","#fc8d62","#8da0cb")) +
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

ggsave("figures/figs_cs4_7shot_by_condition_synthetic_annotation.pdf",width=160,height=60,units="mm",dpi=300,device="pdf")

