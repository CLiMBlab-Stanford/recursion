library(ggplot2)
library(patchwork)
library(tidyverse)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. data  -------
df_pre <- read_csv("processed_dataset/shallow_pretrained_generation.csv")
table(df_pre$Model,df_pre$temperature, df_pre$instruction,df_pre$Seed)
df_pre <- df_pre[,c("Model","Condition","Prompt","Preamble","Response_Pruned","Seed","prediction_new",
                    "temperature","instruction","scored_by_model")]
df_pre_summ <- df_pre %>% 
  group_by(Model,Condition,temperature,instruction) %>% 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper) %>% 
  mutate(Condition=recode(Condition,!!!shallow_condition_labels),
         Condition=factor(Condition, levels=shallow_condition_labels_order),
         Model=recode(Model, !!!pretrained_llm_labels),
         Model=factor(Model, levels=pretrained_llm_labels_orders),
         instruction=case_when(instruction=="declarative"~"Declarative Instruction",
                               instruction=="noinstruction"~"No Instruction",
                               instruction=="story"~"Story Introduction"),
         instruction=factor(instruction, levels=c("No Instruction","Declarative Instruction","Story Introduction"))) 

df_pre_summ_long <- df_pre |> 
  group_by(Model,Condition,temperature,instruction,Preamble) %>% 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(Condition=recode(Condition,!!!shallow_condition_labels),
         Condition=factor(Condition, levels=shallow_condition_labels_order),
         Model=recode(Model, !!!pretrained_llm_labels),
         Model=factor(Model, levels=pretrained_llm_labels_orders),
         instruction=case_when(instruction=="declarative"~"Declarative Instruction",
                               instruction=="noinstruction"~"No Instruction",
                               instruction=="story"~"Story Introduction"),
         instruction=factor(instruction, levels=c("No Instruction","Declarative Instruction","Story Introduction"))) 
  

write_csv(df_pre_summ,"processed_dataset/shallow_pretrained_generation_summ.csv")
write_csv(df_pre_summ_long,"processed_dataset/shallow_pretrained_generation_summ_by_preamble.csv")


## HUMAN DATA
df_human_summ <- read.csv("processed_dataset/shallow_human_generation_summ.csv")

# reshape, relabel human's df to fit pretrained LM's df
df_human_summ <- df_human_summ |> 
  mutate(Condition=condition,
         Model="Human",
         acc_lower=ci_lower,
         acc_upper=ci_upper) |> 
  select(Model,Condition,accuracy,acc_lower,acc_upper)

reorg <- function(df){
  temp = c(0.1, 1.0)
  instr = c("No Instruction", "Declarative Instruction", "Story Introduction")
  df_list = list()
  for(i in temp){
    for(j in instr){
      df$temperature <- i
      df$instruction <- j
      df_list[[length(df_list) + 1]] <- df
    }
  }
  df <- do.call(rbind, df_list)
  return(df)
}

df_human_summ_all <- reorg(df_human_summ)
df_summ <- rbind(df_human_summ_all,df_pre_summ)
df_summ$Model <- factor(df_summ$Model, levels=all_labels_orders)
df_summ$Condition <- factor(df_summ$Condition, levels=shallow_condition_labels_order)
df_summ$instruction <- factor(df_summ$instruction, levels=c("No Instruction", "Declarative Instruction", "Story Introduction"))

# human by preamble

df <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv")
df_human_pre <- df %>% 
  mutate(condition=case_when(condition=="RC_RC_an"~"animate- \n animate",
                             condition=="RC_RC_inan"~"inanimate- \n animate",
                             condition=="sub_ext_RC"~"subject \n RC",
                             condition=="obj_ext_RC"~"object \n RC"),
         condition=factor(condition, levels=c("subject \n RC","object \n RC","inanimate- \n animate","animate- \n animate"))) %>% 
  group_by(condition,preamble) %>% 
  summarise(accuracy=mean(response_verified))

df_human_pre <- df_human_pre |> 
  mutate(Condition=condition,
         Model="Human",
         Preamble=preamble) |> 
  select(Model,Condition,Preamble,accuracy)

df_human_pre_all <- reorg(df_human_pre)
df_summ_point <- rbind(df_human_pre_all,df_pre_summ_long)
df_summ_point$Model <- factor(df_summ_point$Model, levels=all_labels_orders)
df_summ_point$Condition <- factor(df_summ_point$Condition, levels=shallow_condition_labels_order)
df_summ_point$instruction <- factor(df_summ_point$instruction, levels=c("No Instruction", "Declarative Instruction", "Story Introduction"))


# ------- 2. plot (supplemental)  -------
ggplot() +
  geom_point(aes(x=Condition, y=accuracy, color=Model),
             data=df_summ_point,
             alpha=0.9,size=0.2,
             position=position_jitterdodge(jitter.width=0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Condition, y=accuracy, fill=Model), 
           data=df_summ,
           alpha=0.7, color="black",
           width=0.5,stat="identity",linewidth = 0.2,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Condition,ymin=acc_lower,ymax=acc_upper,group=Model), 
                data=df_summ,         
                position=position_dodge(width=0.8), 
                width=0, linewidth=0.2,color="black") +
  facet_grid(instruction~temperature) +
  scale_fill_manual(values=all_colors) +
  scale_color_manual(values=all_colors) +
  labs(x="",y="Accuracy",title="") +
  theme_nhb(5) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_discrete(
    labels = c("Depth 1\n subject RC", "Depth 1\n object RC", "Depth 2\n inanimate", "Depth 2\n animate")
  ) +
  theme(
    axis.text.x = element_text(
      size = 7,
      margin = margin(t = 4)
    ),
    axis.text.y = element_text(size = 7),
    axis.title.y = element_text(
      size = 7,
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
    legend.text = element_text(size = 7),
    legend.key.size = unit(0.3, "cm"),
    strip.text = element_text(size = 7))

ggsave("figures/figs2_llm_shallow_generation_all.pdf",width=150,height=120,units="mm",dpi=300,device="pdf")

# ------- 3. plot (main)  -------

df_summ_sub <- df_summ %>% 
  filter(instruction=="Story Introduction",
         temperature=="0.1")

df_summ_point_sub <- df_summ_point %>% 
  filter(instruction=="Story Introduction",
         temperature=="0.1")

ggplot() +
  geom_point(aes(x=Condition, y=accuracy, color=Model),
             data=df_summ_point_sub,
             alpha=0.92,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Condition, y=accuracy, fill=Model),
           data=df_summ_sub, alpha=0.6,
           width=0.6,stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Condition,ymin=acc_lower,ymax=acc_upper,group=Model), 
                data=df_summ_sub,         
                position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=all_colors) +
  scale_color_manual(values=all_colors) +
  labs(x="",y="Accuracy",title="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_discrete(
    labels = c("Depth 1\n subject RC", "Depth 1\n object RC", "Depth 2\n inanimate", "Depth 2\n animate")
  ) +
  guides(fill = guide_legend(nrow = 2, byrow=TRUE)) + 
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
    legend.text = element_text(size = 8),
    legend.key.size = unit(0.4, "cm"))

ggsave("figures/fig3a_llm_shallow_generation_story_0.1.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")
