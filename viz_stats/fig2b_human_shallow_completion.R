library(ggplot2)
library(patchwork)
library(tidyverse)
library(brms)
library(lme4)
library(lmerTest)
library(emmeans)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. data  -------
df <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv")
df_summ <- df %>% 
  mutate(condition=case_when(condition=="RC_RC_an"~"animate- \n animate",
                             condition=="RC_RC_inan"~"inanimate- \n animate",
                             condition=="sub_ext_RC"~"subject \n RC",
                             condition=="obj_ext_RC"~"object \n RC"),
         condition=factor(condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate"))) %>% 
  group_by(condition) %>% 
  summarise(accuracy=mean(response_verified),
            ci_lower=boot_ci(response_verified,seed=123)$ci_lower,
            ci_upper=boot_ci(response_verified,seed=123)$ci_upper) |> 
  mutate(condition_num=as.numeric(condition))

write_csv(df_summ,"processed_dataset/shallow_human_generation_summ.csv")

df_by_subject <- df %>% 
  mutate(condition=case_when(condition=="RC_RC_an"~"animate- \n animate",
                             condition=="RC_RC_inan"~"inanimate- \n animate",
                             condition=="sub_ext_RC"~"subject \n RC",
                             condition=="obj_ext_RC"~"object \n RC"),
         condition=factor(condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate"))) %>% 
  group_by(condition,participant_id) %>% 
  summarise(accuracy=mean(response_verified))

subject_position <- as.data.frame(cbind(participant_id = unique(df_by_subject$participant_id),
                          x_jitter = runif(length(unique(df_by_subject$participant_id)), -0.15,0.15)))
df_by_subject <- left_join(df_by_subject, subject_position, by="participant_id") |>
  mutate(x_num = as.numeric(condition),
         x_jitter = as.numeric(x_jitter),
         x_jitter = x_num + x_jitter)
  
write_csv(df_by_subject,"processed_dataset/shallow_human_generation_summ_by_subject.csv")

# ------- 2. plot  -------
#p <- 
ggplot() +
  #geom_hline(yintercept = 0, linewidth = 0.65) +
  geom_line(aes(x=x_jitter,y=accuracy,group=participant_id), 
            data=df_by_subject, alpha = 0.1,color="gray90") +
  geom_point(aes(x=x_jitter,y=accuracy,color=condition), 
             data=df_by_subject, size = 1.3, alpha = 0.1, shape = 16) +
  geom_bar(
    aes(x = condition_num, y = accuracy, color = condition),
    data = df_summ,
    stat = "identity",
    width = 0.65,
    fill = NA,
    linewidth = 0.5
  ) +
  geom_errorbar(
    aes(x = condition_num, ymin = ci_lower, ymax = ci_upper),
    data = df_summ,
    width = 0,
    linewidth = 0.5
  ) +
  scale_x_continuous(
    breaks = 1:4,
    labels = c("Depth 1\n subject RC", "Depth 1\n object RC", "Depth 2\n inanimate", "Depth 2\n animate")
  ) +
  labs(
    x = NULL,
    y = "Accuracy"
  ) +
  coord_cartesian(ylim = c(0, 1.05)) +
  scale_y_continuous(
    breaks = c(0, 0.25, 0.5, 0.75, 1),
    labels = c("0", "0.25", "0.50", "0.75", "1")
  ) +
  theme_nhb(10) +
  theme(
    legend.position = "none",
    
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
    )
  ) +
  scale_color_manual(values = c("#0571b0","#92c5de","#ca0020","#f4a582"))

ggsave(
  "figures/fig2b_human_shallow_completion.pdf",
  width = 88,
  height = 50,
  units = "mm",
  device = "pdf"
)


# ------- 3. stats analysis  -------
df_model <- df %>% 
  mutate(participant_id=factor(participant_id),
         preamble=factor(preamble),
         layer=ifelse(condition %in% c("obj_ext_RC","sub_ext_RC"), "1","2"),
         layer=factor(layer, levels=c("1","2")),
         diff=ifelse(condition %in% c("obj_ext_RC","RC_RC_an"),"diff","easy"),
         diff=factor(diff,levels=c("easy","diff")))

lmemodel <- glmer(response_verified ~ layer*diff + (1|participant_id) + (1|preamble),
               data = df_model, family=binomial(link="logit"))

summary(lmemodel)

emm <- emmeans(lmemodel, ~diff|layer)
pairs(emm)

df_model_summ_by_layer <- df_model %>% 
  group_by(layer) %>% 
  summarise(accuracy=mean(response_verified))
