library(tidyverse)
library(lme4)
library(lmerTest)
library(emmeans)

# ------- 0. HELPER FUNCTIONS ---------

MODEL_CONFIGS <- list(
  #"Human" = list(
  #nothing_csv = "../agreement/data/3day_cleaned_accuracy_threshold.csv"
  #   shot_csv = "../agreement/data/3day_cleaned_accuracy_threshold.csv"
  #),
  "GPT 2 (S)" = list(
    nothing_csv = "processed_dataset/agreement/gpt2s_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gpt2s_8shot_filtered.csv"
  ),
  "GPT 2 (M)" = list(
    nothing_csv = "processed_dataset/agreement/gpt2m_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gpt2m_8shot_filtered.csv"
  ),
  "GPT 2 (L)" = list(
    nothing_csv = "processed_dataset/agreement/gpt2l_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gpt2l_8shot_filtered.csv"
  ),
  "GPT 2 (XL)" = list(
    nothing_csv = "processed_dataset/agreement/gpt2xl_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gpt2xl_8shot_filtered.csv"
  ),
  "Llama 2 (13B)" = list(
    nothing_csv = "processed_dataset/agreement/llama213b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/llama213b_8shot_filtered.csv"
  ),
  "Llama 2 (70B)" = list(
    nothing_csv = "processed_dataset/agreement/llama270b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/llama270b_8shot_filtered.csv"
  ),
  "Llama 3 (8B)" = list(
    nothing_csv = "processed_dataset/agreement/llama38b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/llama38b_8shot_filtered.csv"
  ),
  "Llama 3 (70B)" = list(
    nothing_csv = "processed_dataset/agreement/llama370b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/llama370b_8shot_filtered.csv"
  ),
  "OLMo 2 (32B)" = list(
    nothing_csv = "processed_dataset/agreement/olmo232b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/olmo232b_8shot_filtered.csv"
  ),
  "Qwen 3.5 (9B)" = list(
    nothing_csv = "processed_dataset/agreement/qwen359b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/qwen359b_8shot_filtered.csv"
  ),
  "GPT OSS (20B)" = list(
    nothing_csv = "processed_dataset/agreement/gptoss20b_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gptoss20b_8shot_filtered.csv"
  ),
  "Gemma 3" = list(
    nothing_csv = "processed_dataset/agreement/gemma3_noprompt_filtered.csv"
    #shot_csv = "processed_dataset/agreement/gemma3_8shot_filtered.csv"
  )
)

proportion_of <- function(model_name, directory){
  df <- read_csv(directory)
  df_ref <- df  |> 
    filter(pattern=="random") |> 
    mutate(model=model_name,
           accurate=ifelse(correct_surprisal < incorrect_surprisal,1,0)) |> 
    group_by(depth, critical_vb_pos, model) |>
    summarise(mean=mean(accurate)) |> 
    filter(mean<0.50)
  return(df_ref)
}

assemble_random_lms <- function(model_name, directory){
  df <- read_csv(directory)
  df_ref <- df  |> 
    filter(pattern=="random") |> 
    mutate(model=model_name,
           accurate=ifelse(correct_surprisal < incorrect_surprisal,1,0)) |> 
    select(depth, critical_vb_pos, model, topic,accurate)
  return(df_ref)
}

# Q1: N of above/below chance 
df_human <- read_csv("processed_dataset/agreement/human_noprompt_filtered.csv")
df_human_summ <- df_human |> 
  filter(pattern=="random") |> 
  group_by(depth,position) |> 
  summarise(mean=mean(accuracy))

dfs <- list()
for (model_name in names(MODEL_CONFIGS)) {
  config <- MODEL_CONFIGS[[model_name]]
  csv_dir <- config$nothing_csv
  df <- proportion_of(model_name,csv_dir)
  dfs[[model_name]] <- df
}
final_df <- dplyr::bind_rows(dfs)

final_df_summ <- final_df |> 
  group_by(model) |> 
  summarise(num_below_chance = length(model),
            mean = mean(mean))

# Q2: Compare models
dfs_lm <- list()
for (model_name in names(MODEL_CONFIGS)) {
  config <- MODEL_CONFIGS[[model_name]]
  csv_dir <- config$nothing_csv
  df <- assemble_random_lms(model_name,csv_dir)
  dfs_lm[[model_name]] <- df
}
final_df <- dplyr::bind_rows(dfs_lm)
df_lm_model <- final_df |> mutate(model=factor(model),topic=factor(topic))
m_llm <- glmer(accurate~1 + model*depth*critical_vb_pos + (1|topic), data=df_lm_model, family=binomial(link="logit"))
m_llm_sim <- glmer(accurate~1 + model + (1|topic), data=df_lm_model, family=binomial(link="logit"))
anova(m_llm,m_llm_sim)

emm <- emmeans(m_llm, ~ model, type = "response")
as.data.frame(emm) %>% arrange(desc(prob))
pairs(emm, adjust = "tukey")

df_m2 <- df_lm_model |> filter(model %in% c("Gemma 3", "meta-llama/Meta-Llama-3-70B"))
m_llm_gela <- glmer(accurate~1 + model + depth + critical_vb_pos + (1|topic), data=df_m2, family=binomial(link="logit"))
summary(m_llm_gela)

# Q3: Gemma 3 & Humans
df_gemma3 <- df_lm_model |> 
  filter(model=="Gemma 3")

df_human <- df_human |> 
  filter(pattern=="random") |> 
  mutate(accurate=accuracy,
         critical_vb_pos=position,
         topic=theme,
         model="human") |> 
  select(depth, critical_vb_pos, model, topic,accurate)

df_human_llm <- rbind(df_gemma3,df_human) |> 
  mutate(model=factor(model,levels=c("human","Gemma 3")),
         topic=factor(topic))

m_hl <- glmer(accurate~ model + depth + critical_vb_pos + (1|topic), data=df_human_llm, family=binomial(link="logit"))
summary(m_hl)
emm <- emmeans(m_hl, ~ model, type = "response")
as.data.frame(emm) %>% arrange(desc(prob))
pairs(emm, adjust = "tukey")

summary(m_hl)

# Q3: LM samples

calculate_samples <- function(model_name, directory){
  df <- read_csv(directory)
  df_ref <- df |> 
    mutate(model=model_name) |> 
    group_by(model) |> 
    summarise(n=length(model))
  return(df_ref)
}
dfs_lm_count <- list()
for (model_name in names(MODEL_CONFIGS)) {
  config <- MODEL_CONFIGS[[model_name]]
  csv_dir <- config$nothing_csv
  df <- calculate_samples(model_name,csv_dir)
  dfs_lm_count[[model_name]] <- df
}
final_df <- dplyr::bind_rows(dfs_lm_count)

