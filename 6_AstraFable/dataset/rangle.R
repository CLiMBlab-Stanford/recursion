library(tidyverse)
df <- read.csv("deep_generation_all.csv")

df_deepgen_present <- df |> 
  filter(mode!="think",
         temperature%in%c(0.1, NA),
         prompt!="humanexp")

write_csv(df_deepgen_present, "deep_generation_mainpaper.csv")
