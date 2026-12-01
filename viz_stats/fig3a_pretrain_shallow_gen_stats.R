library(tidyverse)
library(emmeans)
library(lme4)
library(lmerTest)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

# ------- 1. PLM data  -------
df_pre <- read_csv("processed_dataset/shallow_pretrained_generation.csv")
table(df_pre$Model,df_pre$temperature, df_pre$instruction,df_pre$Seed)
df_pre <- df_pre[,c("Model","Condition","Prompt","Preamble","Response_Pruned","Seed","prediction_new",
                    "temperature","instruction","scored_by_model")]

df_pre_model <- df_pre %>% 
  mutate(modelSetup=factor(paste0(temperature,instruction,sep="-")),
         modelID=factor(paste0(Model,Seed,sep="-")),
         Condition=factor(Condition,levels=c("sub_ext_RC","obj_ext_RC","RC_RC_an","RC_RC_inan")),
         instruction=factor(instruction),
         Preamble=factor(Preamble))


# stats -------------------------------------------------------------------
m_allplm <- glmer(prediction_new~modelSetup*Condition+(1|Preamble)+(1|modelID),
                data=df_pre_model,
                family=binomial(link="logit"))

emmeans(m_allplm, ~ modelSetup, type="response")


# 2. Human and T0.1/Story PLM ---------------------------------------------
df <- read_csv("../2_center_embedding_generation/generation_shallow/human/human_generation_with_ground_truths.csv") |> 
  mutate(modelID=factor(participant_id),
         Condition=factor(condition),
         Preamble=factor(preamble),
         prediction_new=response_verified,
         Agent="human") |> 
  select(Preamble,Condition,prediction_new,modelID,Agent)
  
df_plmbest <- df_pre_model |> 
  filter(temperature==0.1, instruction=="story") |> 
  mutate(Agent="model") |> 
  select(Preamble,Condition,prediction_new,modelID,Agent)

df_model <- rbind(df,df_plmbest)
m_humanlm <- glmer(prediction_new~Agent*Condition+(1|Preamble)+(1|modelID),
      data=df_model,
      family=binomial(link="logit")) 

summary(m_humanlm)
emmeans(m_humanlm, pairwise~Agent|Condition)
emmeans(m_humanlm, pairwise~Condition|Agent)
