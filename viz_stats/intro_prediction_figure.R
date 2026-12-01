library(ggplot2)
library(tidyverse)

# ------- 0. helper functions -------
source("fig_config.R")
source("functions.R")

x <- seq(-1, 10, length.out=1000)
y_memory <- -0.01 * x + 1.1
#y_memory <- rep(1.10, 500)
logistic_human <- function(x, upper = 1.1, lower = 0.02,
                     midpoint = 1.82, slope = 2.5) {
  lower +
    (upper - lower) /
    (1 + exp(slope * (x - midpoint)))
}
logistic_stats <- function(x, upper = 1.1, lower = 0.02,
                           midpoint = 2, slope = 2.1) {
  lower +
    (upper - lower) /
    (1 + exp(slope * (x - midpoint)))
}



df <- data.frame(x=x, memory=y_memory, human=logistic_human(x), stat=logistic_stats(x))
df_long <- df |> 
  pivot_longer(
    cols = c(memory,human,stat),
    names_to = "condition",
    values_to = "performance"
  ) |> 
  mutate(condition=case_when(condition=="human"~"Human baseline",
                             condition=="memory"~"Memory account",
                             condition=="stat"~"Statistical account"))

ggplot(df_long, aes(x=x, y=performance,color=condition)) +
  geom_hline(yintercept=0, linetype="dotted",color="gray") +
  geom_line(linewidth = 0.8) +
  theme_classic() +
  labs(title="When memory constraints are removed",
       x="Center Embedding Depth",y="Center Embedding Capacity",color="")+
  coord_cartesian(ylim = c(0, 1.2), xlim = c(0,10)) +
  scale_y_continuous(
    breaks = c(0,1.095),
    labels = c("floor","ceiling")
  ) +
  scale_x_continuous(
    breaks = c(0, 10),
    labels = c("0","10")
  ) +
  scale_color_manual(values=c("#636363", "#377eb8", "#e41a1c")) +
  theme_nhb(10) +
  theme(
    plot.title=element_text(size=10,face="plain",hjust=0),
    axis.text.x = element_text(
      size = 6,
      margin = margin(t = 4)
    ),
    axis.title.x=element_text(
      size = 8
    ),
    axis.text.y = element_text(size = 6),
    axis.title.y = element_text(
      size = 8,
      margin = margin(r = 6)
    ),
    plot.margin = margin(
      t = 3,
      r = 10,
      b = 5,
      l = 7,
      unit = "pt"
    ),
    legend.position="top",
    legend.justification = "center",
    legend.text = element_text(size = 6),
    legend.key.size = unit(0.4, "cm"))

ggsave("figures/fig_theory_prediction_new.pdf",width=88,height=70,units="mm",dpi=300,device="pdf")
 
  

