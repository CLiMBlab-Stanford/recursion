library(ggplot2)
library(patchwork)
library(tidyverse)
library(lme4)
library(lmerTest)
library(emmeans)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. data & stats  -------
df <- read_csv("processed_dataset/deep_generation_all.csv")

# need to reorg
df_human <- df %>% 
  filter(model=="human") %>% 
  mutate(Depth=depth,
         mode="NA",
         temperature="NA",
         prompt="NA",
         Seed="NA") %>% 
  select(Depth,model,mode,temperature,prompt,prediction_new,Seed,prolific_id,rt,theme,order,sentence,thinking,output,scored_by_model)

## filter attentionChecks in human participant experiment
df_human_analysis <- read_csv("../2_center_embedding_generation/generation_deep/human/data/claude_annotated_human_completion_after_filter.csv")
sub_analysis <- unique(df_human_analysis$prolific_id)

df_human_filter <- df_human |> 
  filter(prolific_id%in%sub_analysis)

df_llm <- df %>% 
  filter(model != "human") %>% 
  mutate(prolific_id="NA",
         rt="NA",
         theme=Theme,
         order=Order_presentation) %>% 
  select(Depth,model,mode,temperature,prompt,prediction_new,Seed,prolific_id,rt,theme,order,sentence,thinking,output,scored_by_model)  

unique(df_llm$model)

## stats analysis for models 
df_think <- df |> 
  filter(mode=="think")

open_lms=c("gemma3","gptoss","qwen3.5")

df_llm_prompt <- df |> 
  filter(mode=="minthink") |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature),
         model = factor(paste(model,temperature, sep=" ")),
         prompt=factor(prompt,levels=c("declarative","humanexp")),
         accurate=ifelse(prediction_new==TRUE,1,0),
         Depth=as.numeric(Depth),
         theme=factor(theme))

m1 <- glmer(accurate~prompt*Depth + (1|model) , data=df_llm_prompt, family=binomial(link="logit"))
summary(m1)
emmeans(m1,pairwise~prompt,type="response")

# Build a grid across the range of Depth, crossed with your factors
newdat <- expand.grid(
  Depth = seq(min(df_llm_prompt$Depth), max(df_llm_prompt$Depth), length.out = 100),
  prompt = levels(df_llm_prompt$prompt)
)

# Get population-level predictions (re.form=NA excludes random effects)
newdat$pred <- predict(m1, newdata = newdat, type = "response", re.form = NA)

ggplot(newdat, aes(x = Depth, y = pred, color = prompt)) +
  geom_line(linewidth = 1) +
  labs(y = "Predicted probability of completion accuracy", x = "Center Embedding Depth") +
  theme_nhb(10) +
  scale_color_discrete(labels=c("simple declarative","human experiment aligned")) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = 0:10,
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  theme(
    legend.title=element_blank(),
    legend.position = "top"
  )

ggsave("figures/figsn_llm_deep_predicted_trajectory_by_prompt.pdf",width=120,height=100,units="mm",dpi=300,device="pdf")

## stat analysis: choose the best setup for temperature and prompt
df_llm_temperature <- df |> 
  filter(mode=="minthink",
         model %in% open_lms) |> 
  mutate(temperature=factor(temperature,levels=c(1.0,0.1)),
         model = factor(model),
         prompt=factor(prompt,levels=c("declarative","humanexp")),
         accurate=ifelse(prediction_new==TRUE,1,0),
         Depth=as.numeric(Depth),
         theme=factor(theme))
  
m2 <- glmer(accurate~prompt*temperature*Depth + (1|model) , data=df_llm_temperature, family=binomial(link="logit"))
summary(m2)

# choose the declarative and temperature 0.1 instance as the configuration shown in the main paper.

df_summ <- df_llm |> 
  filter(mode=="minthink") |> 
  group_by(model,temperature,prompt) |> 
  summarise(accuracy=mean(prediction_new))



# ------- 2. figure (main)  -------
df_human_summ <- df_human_filter |> 
  group_by(Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper) |> 
  mutate(model="human")

df_human_summ_point <- df_human_filter |> 
  mutate(group=ceiling(theme/10)) |> 
  group_by(Depth,group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group), 
         model = "human") |> 
  select(model,group,accuracy,Depth)

df_model_summ <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature)) |> 
  filter(mode=="minthink",
         temperature!=1.0,
         prompt=="declarative") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature),
         group=ceiling(theme/10)) |> 
  filter(mode=="minthink",
         temperature!=1.0,
         prompt=="declarative") |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))
  
df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))
  
write_csv(df_summ, "processed_dataset/deep_frontier_human__declarative_lm0.1_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human__declarative_lm0.1_summ_point.csv")

colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ, position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=colors) +
  scale_color_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow=TRUE),
         color = "none") + 
  theme(
    axis.text.x = element_text(
      size = 8,
      margin = margin(t = 4)
    ),
    axis.text.y = element_text(size = 8),
    axis.title.y = element_text(
      size = 8,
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
    legend.justification = "left",
    legend.text = element_text(size = 6),
    legend.key.size = unit(0.35, "cm"))

ggsave("figures/fig3d_frontierllm_deep_generation_0.1_declarative.pdf",width=125,height=60,units="mm",dpi=300,device="pdf")

# ------2.1. statistical analysis -----

# let's categorize the levels into 5 bins as cateogical variable.

df_human_model <- df_human_filter |> 
  select(Depth,model,prediction_new,prolific_id,theme)  

df_llm_model <- df_llm |> 
  filter(mode=="minthink",
         temperature %in% c(0.1,NA),
         prompt=="declarative") |> 
  mutate(prolific_id=paste0(model,temperature,Seed,sep="-"),
         model=ifelse(model %in% c("gpt5","gemini"), "proprietary","open")) |> 
  select(Depth,model,prediction_new,prolific_id,theme) 
  
df_humanllm_model <- rbind(df_human_model, df_llm_model)
df_humanllm_model <- df_humanllm_model |> 
  mutate(Depth=as.numeric(Depth),
         prolific_id=factor(prolific_id),
         theme=factor(theme),
         model=factor(model,levels=c("human","open","proprietary")),
         DepthBi=ifelse(Depth>4,1,0),
         DepthFive=case_when(Depth %in% c(0,1)~'0-1',
                             Depth %in% c(2,3,4)~'2-4',
                             Depth %in% c(5,6,7)~'5-7',
                             Depth %in% c(8,9,10)~'8-10'),
         DepthFive=factor(DepthFive, levels=c('0-1','2-4','5-7','8-10')))


m <- glmer(prediction_new ~ model * Depth + (1|theme) + (1|prolific_id),
           data=df_humanllm_model,
           family=binomial(link="logit"))
summary(m)

m1 <- glmer(prediction_new ~ model * DepthBi + (1|theme) + (1|prolific_id),
           data=df_humanllm_model,
           family=binomial(link="logit"))

summary(m1)

emmeans(m1, pairwise ~model|DepthBi)

m2 <- glmer(prediction_new ~ model * DepthFive + (1|theme) + (1|prolific_id),
            data=df_humanllm_model,
            family=binomial(link="logit"))

summary(m2)

emmeans(m2, pairwise ~model|DepthFive)


df_summ <- df_humanllm_model |> 
  group_by(model) |> 
  summarise(mean=mean(prediction_new))

## supplements 1-3 (prompt, vs. temperature)

# ------3. fig sup 1 prompt declarative temperature = 1.0 -----

df_model_summ <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature)) |> 
  filter(mode=="minthink",
         temperature!=0.1,
         prompt=="declarative") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature),
         group=ceiling(theme/10)) |> 
  filter(mode=="minthink",
         temperature!=0.1,
         prompt=="declarative") |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

write_csv(df_summ, "processed_dataset/deep_frontier_human__declarative_1.0_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human__declarative_1.0_summ_point.csv")

colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ, position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=colors) +
  scale_color_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow=TRUE),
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

ggsave("figures/figs4a_frontierllm_deep_generation_1.0_declarative.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")

# ------4. fig sup 2 prompt human experiment temperature = 0.1 -----

df_model_summ <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature)) |> 
  filter(mode=="minthink",
         temperature!=1.0,
         prompt=="humanexp") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature),
         group=ceiling(theme/10)) |> 
  filter(mode=="minthink",
         temperature!=1.0,
         prompt=="humanexp") |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

write_csv(df_summ, "processed_dataset/deep_frontier_human__humanexp_0.1_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human__humanexp_0.1_summ_point.csv")


colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ, position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=colors) +
  scale_color_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow=TRUE),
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

ggsave("figures/figs4b_frontierllm_deep_generation_0.1_humanexp.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")

# ------5. fig sup 3 prompt human experiment temperature = 1.0 -----

df_model_summ <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature)) |> 
  filter(mode=="minthink",
         temperature!=0.1,
         prompt=="humanexp") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_llm |> 
  mutate(temperature=ifelse(is.na(temperature),"null",temperature),
         group=ceiling(theme/10)) |> 
  filter(mode=="minthink",
         temperature!=0.1,
         prompt=="humanexp") |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gemma3"~"Gemma 3 (27B)",
                         model=="gpt5"~"GPT 5",
                         model=="gptoss"~"GPT OSS (20B)",
                         model=="qwen3.5"~"Qwen 3.5 (9B)",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","Qwen 3.5 (9B)","GPT OSS (20B)","GPT 5","Gemma 3 (27B)","Gemini 3 (Flash)")))

write_csv(df_summ, "processed_dataset/deep_frontier_human__humanexp_1.0_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human__humanexp_1.0_summ_point.csv")

colors = c("gray40","#5aae61","#fdae61","#ff7f00","#9970ab","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ, position=position_dodge(width=0.8), 
                width=0, linewidth=0.3,color="black") +
  scale_fill_manual(values=colors) +
  scale_color_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow=TRUE),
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

ggsave("figures/figs4c_frontierllm_deep_generation_1.0_humanexp.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")

# ------6. fig sup 4 prompt declarative THINKING!!! -----

df_model_summ <- df_think |> 
  filter(prompt=="declarative") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_think |> 
  filter(prompt=="declarative") |> 
  mutate(group=ceiling(Theme/10)) |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gpt5"~"GPT 5",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","GPT 5","Gemini 3 (Flash)")))

df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gpt5"~"GPT 5",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","GPT 5","Gemini 3 (Flash)")))

write_csv(df_summ, "processed_dataset/deep_frontier_human_think_declarative_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human_think_declarative_summ_point.csv")

colors = c("gray40","#ff7f00","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",
           linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ,         
                position=position_dodge(width=0.8), width=0, linewidth=0.3,color="black") +
  scale_color_manual(values=colors) +
  scale_fill_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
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
    legend.key.size = unit(0.35, "cm"))

ggsave("figures/figs4d_frontierllm_deep_generation_think_declarative.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")

# ------7. fig sup 4 prompt human experiment THINKING!!! -----

df_model_summ <- df_think |> 
  filter(prompt=="humanexp") |> 
  group_by(model,Depth) |> 
  summarise(accuracy=mean(prediction_new),
            acc_lower=boot_ci(prediction_new)$ci_lower,
            acc_upper=boot_ci(prediction_new)$ci_upper)

df_model_summ_point <- df_think |> 
  mutate(group=ceiling(Theme/10)) |> 
  filter(prompt=="humanexp") |> 
  group_by(model,Depth, group) |> 
  summarise(accuracy=mean(prediction_new)) |> 
  mutate(group=as.character(group)) |> 
  select(model,group,accuracy,Depth)

df_summ <- rbind(df_human_summ,df_model_summ) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gpt5"~"GPT 5",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","GPT 5","Gemini 3 (Flash)")))

df_summ_point <- rbind(df_human_summ_point,df_model_summ_point) |> 
  mutate(model=case_when(model=="gemini"~"Gemini 3 (Flash)",
                         model=="gpt5"~"GPT 5",
                         model=="human"~"Human"),
         model=factor(model,levels=c("Human","GPT 5","Gemini 3 (Flash)")))

write_csv(df_summ, "processed_dataset/deep_frontier_human_think_humanexp_summ.csv")
write_csv(df_summ_point, "processed_dataset/deep_frontier_human_think_humanexp_summ_point.csv")

colors = c("gray40","#ff7f00","#762a83")

ggplot() +
  geom_point(aes(x=Depth, y=accuracy, color=model),
             data=df_summ_point,
             alpha=0.95,size=0.35,
             position=position_jitterdodge(jitter.width = 0.1,dodge.width = 0.8)) +
  geom_bar(aes(x=Depth, y=accuracy, fill=model),
           data=df_summ,
           width=0.6, alpha=0.7,
           stat="identity",color="black",
           linewidth = 0.3,
           position=position_dodge(width=0.8)) +
  geom_errorbar(aes(x=Depth,ymin=acc_lower,ymax=acc_upper,group=model), 
                data=df_summ,         
                position=position_dodge(width=0.8), width=0, linewidth=0.3,color="black") +
  scale_color_manual(values=colors) +
  scale_fill_manual(values=colors) +
  labs(x="Embedding Depth",y="Accuracy",title="",color="") +
  theme_nhb(9) +
  coord_cartesian(ylim = c(0, 1)) +
  scale_y_continuous(
    breaks = c(0,0.25,0.5,0.75, 1),
    labels = c("0","0.25", "0.5", "0.75", "1")
  ) +
  scale_x_continuous(
    breaks = c(0,1,2,3,4,5,6,7,8,9,10),
    labels = c("0","1","2","3","4","5","6","7","8","9","10")
  ) +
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
    legend.key.size = unit(0.35, "cm"))

ggsave("figures/figs4e_frontierllm_deep_generation_think_humanexp.pdf",width=175,height=80,units="mm",dpi=300,device="pdf")

df_morethan5 <- df_model_summ |> 
  filter(Depth>=5)

mean(df_morethan5$accuracy)
