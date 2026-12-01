boot_ci <- function(x, stat_fn = mean, n_boot = 2000, ci_level = 0.95, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  x        <- x[!is.na(x)]
  alpha    <- 1 - ci_level
  obs      <- stat_fn(x)
  boot_dist <- replicate(n_boot, stat_fn(sample(x, replace = TRUE)))
  ci       <- quantile(boot_dist, probs = c(alpha / 2, 1 - alpha / 2))
  list(statistic = obs, ci_lower = ci[[1]], ci_upper = ci[[2]])
}


# ── Function 1: F1 score ───────────────────────────────
f1_score <- function(y_true, y_pred, pos_label = 1) {
  tp <- sum(y_pred == pos_label & y_true == pos_label)
  fp <- sum(y_pred == pos_label & y_true != pos_label)
  fn <- sum(y_pred != pos_label & y_true == pos_label)
  p  <- tp / (tp + fp)
  r  <- tp / (tp + fn)
  2 * p * r / (p + r)
}


# ── Function 2: bootstrapped F1 with 95% CI ───────────
f1_boot_ci <- function(y_true, y_pred, pos_label = 1,
                       n_boot = 2000, ci_level = 0.95, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  n     <- length(y_true)
  alpha <- 1 - ci_level
  obs   <- f1_score(y_true, y_pred, pos_label)
  boot_f1 <- replicate(n_boot, {
    idx <- sample(n, replace = TRUE)
    f1_score(y_true[idx], y_pred[idx], pos_label)
  })
  ci <- quantile(boot_f1, probs = c(alpha / 2, 1 - alpha / 2), na.rm = TRUE)
  list(f1 = obs, ci_lower = ci[[1]], ci_upper = ci[[2]])
}

boot_ci <- function(x, stat_fn = mean, n_boot = 2000, ci_level = 0.95, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  x        <- x[!is.na(x)]
  alpha    <- 1 - ci_level
  obs      <- stat_fn(x)
  boot_dist <- replicate(n_boot, stat_fn(sample(x, replace = TRUE)))
  ci       <- quantile(boot_dist, probs = c(alpha / 2, 1 - alpha / 2))
  list(statistic = obs, ci_lower = ci[[1]], ci_upper = ci[[2]])
}

f1_boot_list <- function(y_true, y_pred, pos_label = 1,
                       n_boot = 2000, ci_level = 0.95, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  n     <- length(y_true)
  alpha <- 1 - ci_level
  obs   <- f1_score(y_true, y_pred, pos_label)
  boot_f1 <- replicate(n_boot, {
    idx <- sample(n, replace = TRUE)
    f1_score(y_true[idx], y_pred[idx], pos_label)
  })
  return(boot_f1)
}