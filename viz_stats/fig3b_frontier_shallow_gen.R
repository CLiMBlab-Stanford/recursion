library(ggplot2)
library(patchwork)
library(tidyverse)
library(lme4)
library(lmerTest)
library(emmeans)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. data & choose the temp  -------
df_fro <- read_csv("processed_dataset/shallow_frontier_generation.csv")
table(df_fro$model,df_fro$Seed)
df_openm <- df_fro |> 
  filter(model%in%c("gemma3 1.0", "gemma3 0.1", "gptoss 1.0", "gptoss 0.1", "qwen3.5 0.1", "qwen3.5 1.0")) |> 
  separate(model, into=c("model","temp"), sep=" ") |> 
  mutate(Preamble=factor(Preamble),
         temp=factor(temp, levels=c("1.0","0.1")),
         model=factor(model,levels=c("gemma3","gptoss","qwen3.5")),
         prediction=ifelse(prediction_new==TRUE,1,0))

lm_temp <- glmer(prediction~model*temp + (1|Preamble), data=df_openm, family=binomial(link="logit"))
summary(lm_temp)
emmeans(lm_temp, pairwise ~ temp, type="response")

# ------- 2. figure (main)  -------

df_main_summ <- df_fro %>%
  filter(model %in% c("gemini","gemma3 0.1","gpt5","gptoss 0.1","qwen3.5 0.1")) |> 
  group_by(model,Condition) %>% 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_main_pre_summ <- df_fro |> 
  filter(model %in% c("gemini","gemma3 0.1","gpt5","gptoss 0.1","qwen3.5 0.1")) |> 
  group_by(model,Condition,Preamble) %>% 
  summarise(accuracy=mean(prediction_new))

df_human_summ <- read.csv("processed_dataset/shallow_human_generation_summ.csv")
# reshape, relabel human's df to fit pretrained LM's df
df_human_summ <- df_human_summ |> 
  mutate(Condition=condition,
         model="Human",
         acc_lower=ci_lower,
         acc_upper=ci_upper) |> 
  select(model,Condition,accuracy,acc_lower,acc_upper)

df <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv")
df_human_pre <- df %>% 
  group_by(condition,preamble) %>% 
  summarise(accuracy=mean(response_verified))

df_human_pre <- df_human_pre |> 
  mutate(Condition=condition,
         model="Human",
         Preamble=preamble) |> 
  select(model,Condition,Preamble,accuracy)
df_human_pre$condition <- NULL

df_summ <- rbind(df_main_summ,df_human_summ)
df_summ <- df_summ |> 
  mutate(Condition=case_when(Condition=="RC_RC_an"~"animate- \n animate",
                           Condition=="RC_RC_inan"~"inanimate- \n animate",
                           Condition=="sub_ext_RC"~"subject \n RC",
                           Condition=="obj_ext_RC"~"object \n RC",
                           TRUE~Condition),
       Condition=factor(Condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate")),
       model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                       model=="gemma3 0.1"~"Gemma 3 (27B)",
                       model=="gpt5"~"GPT 5",
                       model=="gptoss 0.1"~"GPT OSS (20B)",
                       model=="qwen3.5 0.1"~"Qwen 3.5 (9B)",
                       TRUE~model),
       model=factor(model, levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)"))) 

df_summ_pre <- rbind(df_main_pre_summ,df_human_pre)
df_summ_pre <- df_summ_pre |> 
  mutate(Condition=case_when(Condition=="RC_RC_an"~"animate- \n animate",
                             Condition=="RC_RC_inan"~"inanimate- \n animate",
                             Condition=="sub_ext_RC"~"subject \n RC",
                             Condition=="obj_ext_RC"~"object \n RC",
                             TRUE~Condition),
         Condition=factor(Condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate")),
         model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3 0.1"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss 0.1"~"GPT OSS (20B)",
                         model=="qwen3.5 0.1"~"Qwen 3.5 (9B)",
                         TRUE~model),
         model=factor(model, levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)"))) 

write_csv(df_summ, "processed_dataset/shallow_frontier_generation_human_lm0.1_summ.csv")
write_csv(df_summ_pre, "processed_dataset/shallow_frontier_generation_human_lm0.1_summ_preamble.csv")

#colors = c("gray40","#ff7f00","#78c679","#006837","#9970ab","#762a83")
colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Condition, y=accuracy, color=model),
             data=df_summ_pre,alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Condition, y=accuracy, fill=model),
           data=df_summ, alpha=0.7,
           width=0.6, stat="identity",
           color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Condition,ymin=acc_lower,ymax=acc_upper,group=model),
                data=df_summ,         
                position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=colors) +
  scale_color_manual(values=colors) +
  labs(x="",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_x_discrete(
    labels = c("Depth 1\n subject RC", "Depth 1\n object RC", "Depth 2\n inanimate", "Depth 2\n animate")
  ) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  guides(fill = guide_legend(nrow = 2, byrow=TRUE),
         color = "none") + 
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
    legend.title=element_blank(),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 7.5),
    legend.key.size = unit(0.35, "cm"))

ggsave("figures/fig3b_frontierllm_shallow_generation_0.1.pdf",width=88,height=80,units="mm",dpi=300,device="pdf")

## statistical analysis

# ------- 3. figure (supplemental)  -------

df_main_summ <- df_fro %>%
  filter(model %in% c("gemini","gemma3 1.0","gpt5","gptoss 1.0","qwen3.5 1.0")) |> 
  group_by(model,Condition) %>% 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_main_pre_summ <- df_fro |> 
  filter(model %in% c("gemini","gemma3 1.0","gpt5","gptoss 1.0","qwen3.5 1.0")) |> 
  group_by(model,Condition,Preamble) %>% 
  summarise(accuracy=mean(prediction_new))

df_human_summ <- read.csv("processed_dataset/shallow_human_generation_summ.csv")
# reshape, relabel human's df to fit pretrained LM's df
df_human_summ <- df_human_summ |> 
  mutate(Condition=condition,
         model="Human",
         acc_lower=ci_lower,
         acc_upper=ci_upper) |> 
  select(model,Condition,accuracy,acc_lower,acc_upper)

df <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv")
df_human_pre <- df %>% 
  group_by(condition,preamble) %>% 
  summarise(accuracy=mean(response_verified))

df_human_pre <- df_human_pre |> 
  mutate(Condition=condition,
         model="Human",
         Preamble=preamble) |> 
  select(model,Condition,Preamble,accuracy)
df_human_pre$condition <- NULL

df_summ <- rbind(df_main_summ,df_human_summ)
df_summ <- df_summ |> 
  mutate(Condition=case_when(Condition=="RC_RC_an"~"animate- \n animate",
                             Condition=="RC_RC_inan"~"inanimate- \n animate",
                             Condition=="sub_ext_RC"~"subject \n RC",
                             Condition=="obj_ext_RC"~"object \n RC",
                             TRUE~Condition),
         Condition=factor(Condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate")),
         model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3 1.0"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss 1.0"~"GPT OSS (20B)",
                         model=="qwen3.5 1.0"~"Qwen 3.5 (9B)",
                         TRUE~model),
         model=factor(model, levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)"))) 

df_summ_pre <- rbind(df_main_pre_summ,df_human_pre)
df_summ_pre <- df_summ_pre |> 
  mutate(Condition=case_when(Condition=="RC_RC_an"~"animate- \n animate",
                             Condition=="RC_RC_inan"~"inanimate- \n animate",
                             Condition=="sub_ext_RC"~"subject \n RC",
                             Condition=="obj_ext_RC"~"object \n RC",
                             TRUE~Condition),
         Condition=factor(Condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate")),
         model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3 1.0"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss 1.0"~"GPT OSS (20B)",
                         model=="qwen3.5 1.0"~"Qwen 3.5 (9B)",
                         TRUE~model),
         model=factor(model, levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)"))) 

write_csv(df_summ, "processed_dataset/shallow_frontier_generation_human_lm1.0_summ.csv")
write_csv(df_summ_pre, "processed_dataset/shallow_frontier_generation_human_lm1.0_summ_preamble.csv")

colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Condition, y=accuracy, color=model),
             data=df_summ_pre,alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Condition, y=accuracy, fill=model),
           data=df_summ,width=0.6,alpha=0.7,
           stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Condition,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ,         
                position=position_dodge(width=0.8), width=0, 
                linewidth=0.3,color="black") +
  scale_color_manual(values=colors) +
  scale_fill_manual(values=colors) +
  labs(x="",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_x_discrete(
    labels = c("Depth 1\n subject RC", "Depth 1\n object RC", "Depth 2\n inanimate", "Depth 2\n animate")
  ) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  guides(fill = guide_legend(nrow = 2, byrow=TRUE),
         color= "none") + 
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
    legend.title=element_blank(),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 7.5),
    legend.key.size = unit(0.35, "cm"))

ggsave("figures/figs3_frontierllm_shallow_generation_1.0.pdf",width=88,height=80,units="mm",dpi=300,device="pdf")

# ---- 4. stats analysis ----
# we should just focus on temp=0.1
df_fro <- read_csv("processed_dataset/shallow_frontier_generation.csv")
df_human <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv")
prop_models <- c("gemini","gpt5")
df_lm_model <- df_fro |> 
  filter(model%in%c("gemini","gemma3 0.1","gpt5","gptoss 0.1","qwen3.5 0.1")) |> 
  mutate(modelType=ifelse(model%in%prop_models,"proprietary","open"),
         participant_id=paste(model,Seed,sep=" "),
         accurate=ifelse(prediction_new==TRUE,1,0),
         condition=Condition,
         preamble=Preamble) |> 
  select(accurate,condition,modelType,preamble,participant_id)

df_hu_model <- df_human |> 
  mutate(accurate=ifelse(response_verified==TRUE,1,0),
         modelType="human") |> 
  select(accurate,condition,modelType,preamble,participant_id)

df_model <- rbind(df_lm_model,df_hu_model) |> 
  mutate(modelType=factor(modelType,levels=c("human","open","proprietary")),
         condition=factor(condition,levels=c("sub_ext_RC","obj_ext_RC","RC_RC_inan","RC_RC_an")),
         participant_id=factor(participant_id),
         preamble=factor(preamble))

m <- glmer(accurate~modelType*condition+(1|preamble),data=df_model,family=binomial(link="logit"))
summary(m)
emmeans(m,pairwise~modelType|condition)
