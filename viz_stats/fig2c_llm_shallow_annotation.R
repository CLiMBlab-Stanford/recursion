library(ggplot2)
library(patchwork)
library(tidyverse)
library(lme4)
library(lmerTest)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. data  -------
df_claude <- read_csv("../0_summary_dataset/claude_shallow_human_4shot_removeDup.csv")
df_gpt4o <- read_csv("../0_summary_dataset/gpt4o_shallow_human_4shot.csv")
df_gpt5 <- read_csv("../0_summary_dataset/gpt5_shallow_human_4shot.csv")

df_claude$model <- "Claude Sonnet 4"
df_claude <- df_claude[c("item","condition","participant_id","full_sentence","annotation","prediction_new","model","preamble")]
df_gpt4o$model <- "GPT 4o"
df_gpt4o <- df_gpt4o[c("item","condition","participant_id","full_sentence","annotation","prediction_new","model","preamble")]
df_gpt5$model <- "GPT 5"
df_gpt5 <- df_gpt5[c("item","condition","participant_id","full_sentence","annotation","prediction_new","model","preamble")]

df_gpt5 <- df_gpt5 %>% 
  mutate(prediction_new=ifelse(prediction_new=="True",TRUE,FALSE))

df <- rbind(df_claude, df_gpt4o, df_gpt5)
df_summ_wide <- df |> 
  group_by(model,condition) %>% 
  summarise(f1=f1_score(annotation,prediction_new,pos_label=TRUE),
            f1_lower=f1_boot_ci(annotation,prediction_new,pos_label=TRUE)$ci_lower,
            f1_upper=f1_boot_ci(annotation,prediction_new,pos_label=TRUE)$ci_upper) |> 
  mutate(condition=case_when(condition=="RC_RC_an"~"Depth 2\n animate",
                             condition=="RC_RC_inan"~"Depth 2\n inanimate",
                             condition=="sub_ext_RC"~"Depth 1\n subject RC",
                             condition=="obj_ext_RC"~"Depth 1\n object RC"),
         condition=factor(condition, levels=c("Depth 1\n subject RC","Depth 1\n object RC","Depth 2\n inanimate","Depth 2\n animate")),
         model=factor(model,levels=c("Claude Sonnet 4","GPT 5","GPT 4o")))

df_summ <- df |> 
  group_by(model,condition) %>%
  summarise(
    samples = list(f1_boot_list(annotation,prediction_new,pos_label=TRUE)),
    .groups = "drop"
  )

df_summ <- df_summ %>% tidyr::unnest(samples)

df_summ_subject <- df |> 
  group_by(model,condition,participant_id) %>% 
  summarise(f1=f1_score(annotation,prediction_new,pos_label=TRUE)) |> 
  mutate(condition=case_when(condition=="RC_RC_an"~"Depth 2\n animate",
                             condition=="RC_RC_inan"~"Depth 2\n inanimate",
                             condition=="sub_ext_RC"~"Depth 1\n subject RC",
                             condition=="obj_ext_RC"~"Depth 1\n object RC"),
         condition=factor(condition, levels=c("Depth 1\n subject RC","Depth 1\n object RC","Depth 2\n inanimate","Depth 2\n animate")))
  

# ------- 2. plot  -------
df_summ <- df_summ %>% 
  mutate(condition=case_when(condition=="RC_RC_an"~"Depth 2\n animate",
                             condition=="RC_RC_inan"~"Depth 2\n inanimate",
                             condition=="sub_ext_RC"~"Depth 1\n subject RC",
                             condition=="obj_ext_RC"~"Depth 1\n object RC"),
         condition=factor(condition, levels=c("Depth 1\n subject RC","Depth 1\n object RC","Depth 2\n inanimate","Depth 2\n animate")),
         model=factor(model,levels=c("Claude Sonnet 4","GPT 5","GPT 4o")))

df_summ_subject <- df_summ_subject |> 
  mutate(model=factor(model,levels=c("Claude Sonnet 4","GPT 5","GPT 4o")))

ggplot(data=df_summ_subject,aes(x=condition, y=f1)) +
  geom_point(aes(color=model),alpha=0.02, position = position_jitterdodge(dodge.width=0.7,jitter.width=0.2),size=0.1) +
  geom_bar(aes(x=condition, y=f1, color=model),
           data=df_summ_wide,
           stat = "identity",
           position=position_dodge(width=0.7),
           width=0.6, fill=NA) +
  geom_errorbar(
    aes(x = condition, ymin = f1_lower, ymax = f1_upper,group=model),
    data = df_summ_wide,
    width = 0,
    linewidth = 0.5,
    inherit.aes = FALSE,
    position=position_dodge(width=0.7)
  ) +
  labs(x="",y="F1 Score",color="")+
  scale_fill_manual(values=c("#009E73", "#D55E00", "#56B4E9"),guide="none")+
  scale_color_manual(values=c("#009E73", "#D55E00", "#56B4E9"))+
  coord_cartesian(ylim = c(0, 1.05)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  theme_nhb(10) +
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

ggsave("figures/fig2d_llm_shallow_annotation.pdf",width=88,height=60,units="mm",dpi=300,device="pdf")


# ------- 3. stats  -------
df_model <- df |> 
  mutate(participant_id=factor(participant_id),
         model=factor(model,levels=c("GPT 4o","Claude Sonnet 4","GPT 5")),
         condition=factor(condition,levels=c("sub_ext_RC","obj_ext_RC","RC_RC_inan","RC_RC_an")),
         accurate=ifelse(annotation==prediction_new,1,0),
         preamble=factor(preamble))

glm <- glmer(accurate ~ model*condition + (1|participant_id) + (1|preamble),
               data = df_model, family=binomial(link="logit"))

summary(glm)

library(emmeans)

# simple effects on the logit scale
emm_model_within_condition <- emmeans(glm, ~ model | condition)
results <- pairs(emm_model_within_condition, adjust="tukey")
summary(results,infer=TRUE)

emm_condition_within_model <- emmeans(glm, ~ condition | model)
results1 <- pairs(emm_condition_within_model, adjust="tukey")
summary(results1,infer=TRUE)
