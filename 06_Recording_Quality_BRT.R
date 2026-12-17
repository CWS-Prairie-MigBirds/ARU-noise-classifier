# ================================================================
# Recording-quality classifier: raw-covariate binomial BRT
# Good = 1; Borderline and Bad = 0
# Site-grouped CV, independent test evaluation, error diagnostics
# ================================================================

# --- Packages and paths ------------------------------------------
required_packages <- c("dplyr", "stringr", "caret", "ggplot2", "GGally", "pROC", "gbm", "tidyr")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Install missing packages: ", paste(missing_packages, collapse = ", "))
suppressPackageStartupMessages({
  library(dplyr); library(stringr); library(caret); library(ggplot2); 
  library(GGally); library(pROC); library(gbm)
})

# Read data
df <- readRDS("data/complete_noise_dataset.rds")

# Output directories

output_fig <- "graphs"
output_tbl <- "tables"

set.seed(6)


#############
#---01 Remove malfunctions and order factor ------------------------------------
#############

## filtering for only values of y,n ,b in columm good_binary and 
## renaming to good, bad, borderline and ranking good < borderline < bad
df <- df |>
  filter(acceptable %in% c("y", "b", "n")) |>
  mutate(acceptable = factor(acceptable,
                             levels = c("y", "b", "n"),
                             labels = c("Good", "Borderline", "Bad"),
                             ordered = TRUE))

#############
#---02 Split data into training and testing ------------------------------------
#############

##split into 70% of ARU locations for grassland and 30% for testing
set.seed(6)

grassland_df <- df |> 
  filter(habitat == "grassland") |>
  mutate(SSU = str_split_i(site, "/", -1),
         PSU = str_remove(SSU, "-[^-]+$"),
         row_id = row_number())

## ok so we have PSUs with varying numbers of recordings, let's check it out

grass_psu <- grassland_df  %>% group_by(PSU) %>% summarise(n = n())

grass_ssu <- grassland_df  %>% group_by(SSU) %>% summarise(n = n())

## take 70% of the SSUs for training, 
g_ssu_70 <- grass_ssu |> 
  slice_sample(prop = 0.7)

grassland_70 <- grassland_df |>
  filter(SSU %in% g_ssu_70$SSU)

grassland_30 <- grassland_df |>
  filter(!row_id %in% grassland_70$row_id)
  
##split into 70% of SSUs for boreal

### change grouping for boreal to be by SSU = site
boreal_df <- df |> filter(habitat == "boreal")

## pulling PSU out of the path (after the second BBMP)
boreal_df <- boreal_df |>
  mutate(PSU = str_split_fixed(gsub("\\\\", "/", as.character(site)), "/", 7)[, 5],
         SSU = str_split_i(site, "/", -1))

boreal_psu <- boreal_df %>% group_by(PSU) %>% summarise(n = n())
boreal_ssu <- boreal_df %>% group_by(SSU) %>% summarise(n = n())


#splitting into 70% of SSUs
set.seed(6)
b_psu_70 <- boreal_df |>
  distinct(SSU) |>
  slice_sample(prop = 0.7)

##keeping the recording from those SSUs and keep remaining 30% for test data
boreal_70 <- boreal_df |>
  semi_join(b_psu_70, by = "SSU")

boreal_30 <- boreal_df |>
  anti_join(b_psu_70, by = "SSU")

##combining the 70% boreal and grassland
df_70 <- bind_rows(grassland_70, boreal_70)

##combining the 30% boreal and grassland
df_30 <- bind_rows(grassland_30, boreal_30)


# --- 03. Original ratings and binary response; NO SCALING -------
# Accept either source codes y/b/n or already-labeled ratings.
recode_quality <- function(x) {
  x <- as.character(x)
  factor(dplyr::recode(x, y = "Good", b = "Borderline", n = "Bad",
                       .default = x), levels = c("Good", "Borderline", "Bad"), ordered = TRUE)
}

training_70 <- df_70 |> mutate(acceptable_raw = as.character(acceptable),
                              acceptable = recode_quality(acceptable),
                              good_binary = ifelse(is.na(acceptable), NA_integer_,
                                                   as.integer(acceptable == "Good")))

test_30 <- df_30 |> mutate(acceptable_raw = as.character(acceptable),
                              acceptable = recode_quality(acceptable),
                              good_binary = ifelse(is.na(acceptable), NA_integer_,
                                                   as.integer(acceptable == "Good")))
cat("\nUnrecognized/missing training quality ratings:\n")
print(training_70 |> filter(is.na(acceptable)) |> count(acceptable_raw)) #### check for missing values

cat("\nUnrecognized/missing test quality ratings:\n")
print(test_30 |> filter(is.na(acceptable)) |> count(acceptable_raw))#### check for missing values

print(table(training_70$acceptable, training_70$good_binary, useNA = "ifany")) #### check on the recoding of the response to a binary variable

print(table(test_30$acceptable, test_30$good_binary, useNA = "ifany"))#### check on the recoding of the response to a binary variable



# Subset to Five predictors retained from the original selected candidate set. # see the ordinal regression modeling for covariate screening
# BRTs handle monotone rescaling and do not need z-scoring.
brt_vars <- c("lowfreq_ratio", "rms", "bgn_bird_med", "pow_low_med", "ent_low_med")


# --- 05. Complete-case BRT datasets, retaining raw values -------
brt_required <- c(brt_vars, "good_binary", "acceptable", "site", "habitat")
brt_train <- training_70 |> filter(if_all(all_of(brt_required), ~ !is.na(.x)))
brt_test <- test_30 |> filter(if_all(all_of(brt_required), ~ !is.na(.x)))

### remove recordings with missing or non-finite acoustic predictor values
for (nm in brt_vars) {
  brt_train <- brt_train |> filter(is.finite(.data[[nm]]))
  brt_test <- brt_test |> filter(is.finite(.data[[nm]]))
}

cat("\nBRT training rows:", nrow(brt_train), "of", nrow(training_70), "\n")
cat("BRT withheld test rows:", nrow(brt_test), "of", nrow(test_30), "\n")

### Verify that the training and test datasets contain valid binary response values and ensure that recordings from the same site do not appear in both datasets.
stopifnot(nrow(brt_train) > 0, nrow(brt_test) > 0,
          all(brt_train$good_binary %in% 0:1), all(brt_test$good_binary %in% 0:1),
          length(unique(brt_train$good_binary)) == 2,
          length(unique(brt_test$good_binary)) == 2)
shared_sites <- intersect(unique(brt_train$site), unique(brt_test$site))
if (length(shared_sites)) stop("Site leakage between train/test: ", length(shared_sites), " sites")


# --- 06. Five-fold site-grouped cross-validation ---------------
set.seed(6)
K <- 5L ##### number of CV folds

sites <- unique(brt_train$site)
if (length(sites) < K) stop("Fewer sites than CV folds")
site_folds <- data.frame(site = sites,
                         fold = sample(rep(seq_len(K), length.out = length(sites))))

brt_train_cv <- brt_train |> left_join(site_folds, by = "site")

stopifnot(!anyNA(brt_train_cv$fold),
          all((brt_train_cv |> count(site) |> pull(n)) > 0))

fold_class_check <- brt_train_cv |> group_by(fold) |>
  summarise(n = n(), n_good = sum(good_binary == 1),
            n_not_good = sum(good_binary == 0), .groups = "drop")
print(fold_class_check)

if (any(fold_class_check$n_good == 0 | fold_class_check$n_not_good == 0))
  stop("At least one CV fold lacks a response class. Change site fold assignment.")

# --- 07. Hyperparameter tuning by out-of-fold Brier score ------
tree_grid <- c(500, 1000, 1500, 2000, 3000, 4000)

hyper_grid <- expand.grid(interaction.depth = c(1, 2, 3),
                          shrinkage = c(0.005, 0.01, 0.02))

brt_formula <- stats::reformulate(brt_vars, response = "good_binary")

cv_results_list <- list()
oof_predictions <- list()

result_id <- 1L ### initializes a counter to store the results of each BRT hyperparameter combination.

set.seed(6)
for (h in seq_len(nrow(hyper_grid))) {
  depth <- hyper_grid$interaction.depth[h]
  shrink <- hyper_grid$shrinkage[h]
  cat("\nTuning depth =", depth, "shrinkage =", shrink, "\n")
  oof_matrix <- matrix(NA_real_, nrow(brt_train_cv), length(tree_grid))
  for (k in seq_len(K)) {
    train_idx <- which(brt_train_cv$fold != k)
    valid_idx <- which(brt_train_cv$fold == k)
    brt_fold <- gbm::gbm(brt_formula, data = brt_train_cv[train_idx, ],
                         distribution = "bernoulli", n.trees = max(tree_grid),
                         interaction.depth = depth, shrinkage = shrink,
                         n.minobsinnode = 10, bag.fraction = 0.7,
                         train.fraction = 1, cv.folds = 0, verbose = FALSE)
    for (j in seq_along(tree_grid)) {
      oof_matrix[valid_idx, j] <- as.numeric(predict(
        brt_fold, newdata = brt_train_cv[valid_idx, ],
        n.trees = tree_grid[j], type = "response"))
    }
  }
  stopifnot(all(is.finite(oof_matrix)))
  for (j in seq_along(tree_grid)) {
    prob <- oof_matrix[, j]
    roc_obj <- pROC::roc(brt_train_cv$good_binary, prob,
                         levels = c(0, 1), direction = "<", quiet = TRUE)
    cv_results_list[[result_id]] <- data.frame(
      n.trees = tree_grid[j], interaction.depth = depth, shrinkage = shrink,
      Brier = mean((brt_train_cv$good_binary - prob)^2),
      AUC = as.numeric(pROC::auc(roc_obj)))
    key <- paste(tree_grid[j], depth, shrink, sep = "_")
    oof_predictions[[key]] <- prob
    result_id <- result_id + 1L
  }
}

cv_results <- bind_rows(cv_results_list) |> arrange(Brier, desc(AUC))

cat("\n--- TOP 15 HYPERPARAMETER COMBINATIONS ---\n")
print(head(cv_results, 15))

best_params <- slice_head(cv_results, n = 1)
print(best_params)

best_trees <- best_params$n.trees[[1]]
best_depth <- best_params$interaction.depth[[1]]
best_shrinkage <- best_params$shrinkage[[1]]
best_key <- paste(best_trees, best_depth, best_shrinkage, sep = "_")

brt_train_cv$p_oof <- oof_predictions[[best_key]]
stopifnot(length(brt_train_cv$p_oof) == nrow(brt_train_cv),
          all(is.finite(brt_train_cv$p_oof)))




# --- 08. Threshold optimization on site-grouped OOF predictions -
# These are empirical contamination targets, NOT upper confidence bounds.
contam_rate <- 0.02 #### target rate of prediction contamination ( predicted Good but actually truly bad)
min_pred_good <- 50L #### minimum number of recordings that must be classified as Good for a candidate B
default_cut <- 0.50
thresholds <- seq(0.50, 0.995, by = 0.005)

evaluate_threshold <- function(prob, obs, threshold) {
  obs <- as.character(obs)
  stopifnot(length(prob) == length(obs), all(is.finite(prob)), !anyNA(obs))
  selected <- prob >= threshold
  n_selected <- sum(selected)
  good_to_good <- sum(selected & obs == "Good")
  bad_to_good <- sum(selected & obs == "Bad")
  borderline_to_good <- sum(selected & obs == "Borderline")
  n_good <- sum(obs == "Good")
  data.frame(threshold = threshold, N_pred_Good = n_selected,
             Good_to_Good = good_to_good, Bad_to_Good = bad_to_good,
             Borderline_to_Good = borderline_to_good,
             Bad_contamination = if (n_selected) bad_to_good / n_selected else NA_real_,
             Good_precision = if (n_selected) good_to_good / n_selected else NA_real_,
             Good_recall = if (n_good) good_to_good / n_good else NA_real_)
}

brt_cv_thresholds <- bind_rows(lapply(thresholds, function(t)
  evaluate_threshold(brt_train_cv$p_oof, brt_train_cv$acceptable, t)))

best_brt_cv <- brt_cv_thresholds |>
  filter(!is.na(Bad_contamination), Bad_contamination <= contam_rate,
         N_pred_Good >= min_pred_good) |>
  arrange(desc(Good_recall), desc(Good_precision), threshold) |>
  slice_head(n = 1)

cat("\n--- OPTIMIZED CV THRESHOLD ---\n")
print(best_brt_cv)
if (nrow(best_brt_cv) != 1L)
  stop("No threshold meets contamination/minimum selection constraints; inspect brt_cv_thresholds")
optimized_cut <- best_brt_cv$threshold[[1]]

################################################################################
######## --- 9. Fit the final BRT model using all training recordings ---------
set.seed(6)
brt_final <- gbm::gbm(brt_formula, data = brt_train,
                      distribution = "bernoulli", n.trees = best_trees,
                      interaction.depth = best_depth, shrinkage = best_shrinkage,
                      n.minobsinnode = 10, bag.fraction = 0.7,
                      train.fraction = 1, cv.folds = 0, verbose = FALSE)
p_train <- as.numeric(predict(brt_final, newdata = brt_train,
                              n.trees = best_trees, type = "response"))
p_test <- as.numeric(predict(brt_final, newdata = brt_test,
                             n.trees = best_trees, type = "response"))
p_brt_final <- p_test
stopifnot(length(p_train) == nrow(brt_train), length(p_test) == nrow(brt_test),
          all(is.finite(p_train)), all(is.finite(p_test)))


# --- 10. Withheld-test AUC, Brier and calibration --------------
roc_brt <- pROC::roc(brt_test$good_binary, p_test,
                     levels = c(0, 1), direction = "<", quiet = TRUE)

auc_brt_final <- as.numeric(pROC::auc(roc_brt))

brier_brt_final <- mean((brt_test$good_binary - p_test)^2)

cat("\n--- WITHHELD TEST PROBABILITY PERFORMANCE ---\n")
cat("AUC:", auc_brt_final, " Brier:", brier_brt_final, "\n")
print(pROC::ci.auc(roc_brt))

calibration_brt <- data.frame(observed = brt_test$good_binary, predicted = p_test) |>
  mutate(bin = ntile(predicted, min(10L, length(predicted)))) |>
  group_by(bin) |>
  summarise(mean_predicted = mean(predicted), observed_good_rate = mean(observed),
            n = n(), .groups = "drop")

calibration_plot <- ggplot(calibration_brt, aes(mean_predicted, observed_good_rate)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_point(aes(size = n)) + geom_line() +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "Mean predicted P(Good)", y = "Observed proportion Good",
       title = "BRT calibration: withheld test") + theme_classic()
print(calibration_plot)

ggsave(file.path(output_fig, "BRT_calibration.png"), calibration_plot,
       width = 6, height = 5, dpi = 600, bg = "white")


# --- 11. Compare default and optimized thresholds -------------
classify_brt <- function(prob, threshold) factor(
  ifelse(prob >= threshold, "Good", "Not Good"), levels = c("Good", "Not Good"))


### note that predicted good vs bad are being compared to the original good, borderline, bad categories
evaluate_brt <- function(obs, pred, dataset, method) {
  obs <- factor(as.character(obs), levels = c("Good", "Borderline", "Bad"))
  tab <- table(Observed = obs, Predicted = pred)
  n_selected <- sum(tab[, "Good"])
  n_true_good <- sum(tab["Good", ])
  data.frame(Dataset = dataset, Method = method, N_pred_Good = n_selected,
             Good_to_Good = unname(tab["Good", "Good"]),
             Bad_to_Good = unname(tab["Bad", "Good"]),
             Borderline_to_Good = unname(tab["Borderline", "Good"]),
             Good_precision = if (n_selected) tab["Good", "Good"] / n_selected else NA_real_,
             Good_recall = if (n_true_good) tab["Good", "Good"] / n_true_good else NA_real_,
             Bad_contamination = if (n_selected) tab["Bad", "Good"] / n_selected else NA_real_)
}

obs_train <- factor(brt_train$acceptable, levels = c("Good", "Borderline", "Bad"))

obs_test <- factor(brt_test$acceptable, levels = c("Good", "Borderline", "Bad"))

obs_cv <- factor(brt_train_cv$acceptable, levels = c("Good", "Borderline", "Bad"))

pred_train_default <- classify_brt(p_train, default_cut)

pred_train_optimized <- classify_brt(p_train, optimized_cut)

pred_test_default <- classify_brt(p_test, default_cut)

pred_test_optimized <- classify_brt(p_test, optimized_cut)

pred_cv_default <- classify_brt(brt_train_cv$p_oof, default_cut)

pred_cv_optimized <- classify_brt(brt_train_cv$p_oof, optimized_cut)

comparison_brt <- bind_rows(
  evaluate_brt(obs_train, pred_train_default, "Training (resubstitution)", "Default"),
  evaluate_brt(obs_train, pred_train_optimized, "Training (resubstitution)", "Optimized"),
  evaluate_brt(obs_test, pred_test_default, "Withheld test", "Default"),
  evaluate_brt(obs_test, pred_test_optimized, "Withheld test", "Optimized"))

comparison_cv <- bind_rows(
  evaluate_brt(obs_cv, pred_cv_default, "Site-grouped CV", "Default"),
  evaluate_brt(obs_cv, pred_cv_optimized, "Site-grouped CV", "Optimized"))

comparison_final <- comparison_brt |> filter(Dataset == "Withheld test")

cat("\n--- TRAINING AND WITHHELD TEST COMPARISON ---\n")
print(comparison_brt, row.names = FALSE)

cat("\n--- SITE-GROUPED CV COMPARISON ---\n")
print(comparison_cv, row.names = FALSE)

cat("\n--- REPORT: WITHHELD TEST ---\n")
print(comparison_final, row.names = FALSE)

for (dataset in c("Training", "Withheld test", "Site-grouped CV")) {
  obs <- switch(dataset, Training = obs_train, `Withheld test` = obs_test,
                `Site-grouped CV` = obs_cv)
  probs <- switch(dataset, Training = p_train, `Withheld test` = p_test,
                  `Site-grouped CV` = brt_train_cv$p_oof)
  for (method in c("Default", "Optimized")) {
    cut <- if (method == "Default") default_cut else optimized_cut
    cat("\n---", dataset, method, "three-category confusion table ---\n")
    print(table(Observed = obs, Predicted = classify_brt(probs, cut)))
    obs_binary <- factor(ifelse(obs == "Good", "Good", "Not Good"),
                         levels = c("Good", "Not Good"))
    cat("\n---", dataset, method, "caret binary confusion matrix ---\n")
    print(caret::confusionMatrix(classify_brt(probs, cut), obs_binary,
                                 positive = "Good", mode = "everything"))
  }
}

round_numeric <- function(x) {
  x[] <- lapply(x, function(v) if (is.numeric(v)) round(v, 3) else v)
  x
}

write.csv(round_numeric(comparison_brt), file.path(output_tbl, "comparison_brt.csv"), row.names = FALSE)
write.csv(round_numeric(comparison_cv), file.path(output_tbl, "comparison_brt_cv.csv"), row.names = FALSE)
write.csv(round_numeric(comparison_final), file.path(output_tbl, "comparison_brt_withheld.csv"), row.names = FALSE)
write.csv(cv_results, file.path(output_tbl, "BRT_hyperparameter_CV.csv"), row.names = FALSE)
write.csv(brt_cv_thresholds, file.path(output_tbl, "BRT_threshold_grid.csv"), row.names = FALSE)

# --- 12. Examine Bad recordings predicted as Good (BRT) -------

# All diagnostics use the withheld test set and the threshold
# optimized using training site-grouped CV predictions.

threshold <- optimized_cut

test_diagnostics <- brt_test |>
  mutate(
    prob_good = p_test,
    predicted = as.character(classify_brt(p_test, threshold))
  )

# Identify Bad recordings incorrectly predicted Good
bad_high_good <- test_diagnostics |>
  filter(
    acceptable == "Bad",
    predicted == "Good"
  ) |>
  arrange(desc(prob_good))

cat("\n--- BAD RECORDINGS PREDICTED GOOD ---\n")
cat("Number:", nrow(bad_high_good), "\n")

# Report full file path instead of site
print(
  bad_high_good |>
    select(
      file,
      habitat,
      acceptable,
      prob_good,
      all_of(brt_vars)
    ),
  width = Inf,
  n = Inf
)

# Export individual recordings with full file paths
write.csv(
  bad_high_good |>
    select(
      file,
      habitat,
      acceptable,
      prob_good,
      all_of(brt_vars)
    ),
  file.path(output_tbl, "BRT_Bad_predicted_Good.csv"),
  row.names = FALSE
)


# --- Compare observed Good and Bad among predicted Good --------

selected_good_bad <- test_diagnostics |>
  filter(
    predicted == "Good",
    acceptable %in% c("Good", "Bad")
  ) |>
  group_by(acceptable) |>
  summarise(
    n = n(),
    across(all_of(brt_vars), ~ mean(.x)),
    .groups = "drop"
  )

cat("\n--- OBSERVED GOOD VS BAD AMONG PREDICTED GOOD ---\n")
print(selected_good_bad)


# --- Examine individual Bad-to-Good errors ---------------------

# List each incorrectly classified recording by full file path
bad_error_files <- bad_high_good |>
  select(
    file,
    habitat,
    prob_good,
    all_of(brt_vars)
  ) |>
  arrange(desc(prob_good))

cat("\n--- BAD-TO-GOOD ERRORS BY FILE ---\n")

print(
  bad_error_files,
  width = Inf,
  n = Inf
)


# --- Examine concentration of errors by site -------------------

# Retain site grouping to determine whether errors are
# concentrated at particular recording locations.

bad_error_sites <- bad_high_good |>
  count(site, habitat, sort = TRUE)

cat("\n--- BAD-TO-GOOD ERRORS BY SITE ---\n")
print(bad_error_sites)


# --- Calculate site-specific error rates -----------------------

site_error_rates <- test_diagnostics |>
  mutate(
    bad_to_good = acceptable == "Bad" &
      predicted == "Good"
  ) |>
  group_by(site, habitat) |>
  summarise(
    n_total = n(),
    n_bad = sum(acceptable == "Bad"),
    n_bad_to_good = sum(bad_to_good),

    bad_error_rate = ifelse(
      n_bad > 0,
      n_bad_to_good / n_bad,
      NA_real_
    ),

    .groups = "drop"
  ) |>
  filter(n_bad_to_good > 0) |>
  arrange(desc(n_bad_to_good))

cat("\n--- SITE-SPECIFIC BAD ERROR RATES ---\n")

print(site_error_rates)


# --- Export results --------------------------------------------

write.csv(
  bad_error_files,
  file.path(output_tbl, "BRT_Bad_errors_by_file.csv"),
  row.names = FALSE
)

write.csv(
  site_error_rates,
  file.path(output_tbl, "BRT_Bad_error_by_site.csv"),
  row.names = FALSE
)

# --- 13. Compare correctly and incorrectly identified Bad Recordings and their accoustic characteristics------
bad_diagnostics <- test_diagnostics |>
  filter(acceptable == "Bad") |>
  mutate(classification = ifelse(predicted == "Good", "Bad predicted Good",
                                 "Bad correctly rejected"))
bad_comparison <- bad_diagnostics |>
  group_by(classification) |>
  summarise(n = n(), across(all_of(brt_vars), ~ mean(.x)), .groups = "drop")

cat("\n--- BAD ERROR VS CORRECT REJECTION (RAW COVARIATES) ---\n")
print(bad_comparison)

write.csv(bad_comparison, file.path(output_tbl, "BRT_Bad_comparison.csv"), row.names = FALSE)


# --- 14. Compare covariates for Bad recordings separately by habitat ----------
bad_comparison_habitat <- bad_diagnostics |>
  group_by(habitat, classification) |>
  summarise(n = n(), across(all_of(brt_vars), ~ mean(.x), .names = "mean_{.col}"),
            .groups = "drop")
cat("\n--- BAD RECORDING ERRORS BY HABITAT (RAW COVARIATES) ---\n")
print(bad_comparison_habitat)

write.csv(bad_comparison_habitat,
          file.path(output_tbl, "BRT_Bad_comparison_by_habitat.csv"), row.names = FALSE)




# --- 15. Examine Variable importance in the final BRT-----------------------------------
var_imp <- summary(brt_final, n.trees = best_trees, plotit = FALSE) |>
  mutate(Variable = recode(var, lowfreq_ratio = "Low-frequency ratio",
                           rms = "RMS amplitude",
                           bgn_bird_med = "Background noise in bird-band",
                           pow_low_med = "Low-frequency power",
                           ent_low_med = "Low-frequency entropy"))
print(var_imp)

v_imp <- ggplot(var_imp, aes(x = reorder(Variable, rel.inf), y = rel.inf)) +
  geom_col(fill = "steelblue", width = 0.7) + coord_flip() +
  labs(title = "Acoustic Predictors of Recording Quality",
       subtitle = "Final Tuned Binomial BRT", x = NULL,
       y = "Relative influence (%)") + theme_classic(base_size = 13)
print(v_imp)

ggsave(file.path(output_fig, "BRT_variable_importance.png"), v_imp,
       width = 10, height = 3.8, dpi = 600, bg = "white")

# --- 16. Probability-scale partial dependence on RAW x-axis ----
# All predictions and x-axis values use unscaled original covariates.
# PDPs may extrapolate across unrealistic combinations of correlated variables.
pdp_vars <- c("rms", "lowfreq_ratio", "ent_low_med")
var_labels <- c(rms = "A. RMS amplitude", lowfreq_ratio = "B. Low-frequency ratio",
                ent_low_med = "C. Low-frequency entropy")

calculate_pdp <- function(model, data, variable, n.trees, n_grid = 100) {
  x <- data[[variable]]
  limits <- quantile(x, c(0.01, 0.99), na.rm = TRUE)
  x_grid <- if (limits[[1]] == limits[[2]]) limits[[1]] else
    seq(limits[[1]], limits[[2]], length.out = n_grid)
  pdp <- data.frame(value = x_grid, probability = NA_real_)
  for (i in seq_along(x_grid)) {
    newdata <- data
    newdata[[variable]] <- x_grid[i]
    pdp$probability[i] <- mean(as.numeric(predict(
      model, newdata = newdata, n.trees = n.trees, type = "response")))
  }
  pdp$variable <- variable
  pdp
}

pdp_results <- bind_rows(lapply(pdp_vars, function(v)
  calculate_pdp(brt_final, brt_train, v, best_trees))) |>
  mutate(Variable = factor(variable, levels = pdp_vars, labels = var_labels[pdp_vars]))

pdp_plot <- ggplot(pdp_results, aes(value, probability)) +
  geom_line(colour = "#21618C", linewidth = 1.1) +
  facet_wrap(~ Variable, scales = "free_x", nrow = 1) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2),
                     expand = expansion(mult = c(0.02, 0.02))) +
  labs(x = "Acoustic predictor (original scale)", y = "Partial dependence: P(Good)") +
  theme_classic(base_size = 13) +
  theme(strip.background = element_blank(), strip.text = element_text(size = 12, face = "bold"),
        axis.title = element_text(size = 12),
        axis.text = element_text(size = 10, colour = "black"),
        panel.spacing = grid::unit(1.2, "lines"))
print(pdp_plot)

ggsave(file.path(output_fig, "BRT_partial_dependence.png"), pdp_plot,
       width = 10, height = 3.8, dpi = 600, bg = "white")

write.csv(pdp_results, file.path(output_tbl, "BRT_partial_dependence_data.csv"), row.names = FALSE)

# --- 17. Evaluate whether misclassification differes by amphibian/insect noise presence-------------
#############
#--- BRT misclassification by amphibian/insect noise -----------
#############

# --- Build results table ------------------------------------

res_brt_f <- brt_test |>
  mutate(
    observed = factor(
      as.character(acceptable),
      levels = c("Good", "Borderline", "Bad")
    ),

    pred_base = factor(
      ifelse(p_test >= default_cut, "Good", "Not Good"),
      levels = c("Good", "Not Good")
    ),

    pred_opt = factor(
      ifelse(p_test >= optimized_cut, "Good", "Not Good"),
      levels = c("Good", "Not Good")
    ),

    group = tolower(trimws(as.character(amphibian_insect)))
  ) |>

  # Remove DNC observations
  filter(
    group %in% c("y", "n"),
    !is.na(observed)
  ) |>

  # Identify misclassifications
  mutate(
    wrong_base = case_when(
      observed == "Good" ~ pred_base != "Good",
      observed %in% c("Borderline", "Bad") ~ pred_base == "Good"
    ),

    wrong_opt = case_when(
      observed == "Good" ~ pred_opt != "Good",
      observed %in% c("Borderline", "Bad") ~ pred_opt == "Good"
    )
  )


# --- Function to tabulate misclassifications ----------------

make_mis_tbl <- function(wrong_col, pred_col) {

  res_brt_f |>
    filter(.data[[wrong_col]]) |>
    count(
      group,
      observed,
      pred = .data[[pred_col]]
    ) |>
    pivot_wider(
      names_from = pred,
      values_from = n,
      values_fill = 0
    ) |>
    arrange(group, observed)
}


# --- Default threshold -------------------------------------

mis_brt_base <- make_mis_tbl(
  "wrong_base",
  "pred_base"
)


# --- Optimized threshold -----------------------------------

mis_brt_opt <- make_mis_tbl(
  "wrong_opt",
  "pred_opt"
)


# --- Display results ---------------------------------------

cat("\n--- BRT MISCLASSIFICATIONS: DEFAULT THRESHOLD ---\n")
print(mis_brt_base)

cat("\n--- BRT MISCLASSIFICATIONS: OPTIMIZED THRESHOLD ---\n")
print(mis_brt_opt)

#############
#--- BRT misclassification percentages -------------------------
#############

brt_noise_summary <- res_brt_f |>
  group_by(group, observed) |>
  summarise(
    n_total = n(),

    n_misclassified_default = sum(wrong_base),

    n_misclassified_optimized = sum(wrong_opt),

    pct_default =
      100 * n_misclassified_default / n_total,

    pct_optimized =
      100 * n_misclassified_optimized / n_total,

    .groups = "drop"
  )

print(brt_noise_summary)

#############
#--- Plot BRT misclassification by noise status -----------------
#############

brt_plot_data <- brt_noise_summary |>
  mutate(
    noise_status = factor(
      group,
      levels = c("y", "n"),
      labels = c("Noise present", "No noise present")
    ),

    observed = factor(
      observed,
      levels = c("Good", "Borderline", "Bad")
    ),

    percent_label = paste0(
      round(pct_optimized, 1),
      "%"
    )
  )


brt_noise_plot <- ggplot(
  brt_plot_data,
  aes(
    x = observed,
    y = pct_optimized,
    fill = noise_status
  )
) +

  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7
  ) +

  geom_text(
    aes(label = percent_label),
    position = position_dodge(width = 0.8),
    vjust = -0.4,
    size = 4.5
  ) +

  scale_fill_manual(
    values = c(
      "Noise present" = "darkgreen",
      "No noise present" = "grey75"
    )
  ) +

  scale_y_continuous(
    limits = c(0, 105),
    breaks = seq(0, 100, 25)
  ) +

  labs(
    x = "Rater score",
    y = "% Misclassified",
    fill = NULL
  ) +

  theme_minimal(base_size = 15) +

  theme(
    legend.position = "right",
    legend.text = element_text(size = 13),
    axis.title = element_text(size = 16),
    axis.text = element_text(size = 13)
  )

print(brt_noise_plot)


ggsave(filename = file.path(output_fig,"BRT_misclassification_amphibian_insect.png"),  plot = brt_noise_plot,
  width = 8,
  height = 8,
  units = "in",
  dpi = 600,
  bg = "white"
)


# --- Export summary ---------------------------------------

write.csv(brt_plot_data, file = file.path(output_tbl, "BRT_misclassification_amphibian_insect.csv"), row.names = FALSE)


#### 18 Examine Bad contamination by insect/amphibian presence
#############
#--- 18. Bad contamination by amphibian/insect noise -----------
#############

# --- 18a. Prepare withheld test data ---------------------------

# Verify prediction alignment
stopifnot(
  length(p_test) == nrow(brt_test),
  all(is.finite(p_test)),
  length(default_cut) == 1,
  length(optimized_cut) == 1
)

res_brt_f <- brt_test |>
  mutate(

    observed = factor(
      as.character(acceptable),
      levels = c("Good", "Borderline", "Bad")
    ),

    prob_good = as.numeric(p_test),

    # Default BRT classification
    pred_base = ifelse(
      prob_good >= default_cut,
      "Good",
      "Not Good"
    ),

    # Optimized BRT classification
    pred_opt = ifelse(
      prob_good >= optimized_cut,
      "Good",
      "Not Good"
    ),

    # Original amphibian/insect noise codes
    group = tolower(
      trimws(as.character(amphibian_insect))
    )
  ) |>

  # Exclude DNC recordings
  filter(
    group %in% c("y", "n"),
    !is.na(observed)
  ) |>

  # Recode noise categories
  mutate(
    noise_status = factor(
      group,
      levels = c("y", "n"),
      labels = c(
        "Noise present",
        "No noise present"
      )
    )
  )


# --- 18b. Convert predictions to long format -------------------

# Each recording contributes one prediction for each threshold.

brt_long <- res_brt_f |>
  select(
    file,
    observed,
    noise_status,
    pred_base,
    pred_opt
  ) |>

  pivot_longer(
    cols = c(pred_base, pred_opt),
    names_to = "threshold_method",
    values_to = "predicted"
  ) |>

  mutate(
    threshold_method = factor(
      threshold_method,
      levels = c("pred_base", "pred_opt"),
      labels = c(
        "Default threshold (0.50)",
        paste0(
          "Optimized threshold (",
          round(optimized_cut, 3),
          ")"
        )
      )
    )
  )


# --- 18c. Calculate Bad contamination --------------------------

# Denominator:
# All recordings predicted Good within each noise group.
#
# Numerator:
# Recordings predicted Good that were actually Bad.

brt_contamination <- brt_long |>
  group_by(
    threshold_method,
    noise_status,
    .drop = FALSE
  ) |>

  summarise(

    # Total recordings in this noise group
    n_total = n(),

    # Number predicted Good
    n_pred_good = sum(predicted == "Good"),

    # Number actually Good and predicted Good
    n_good_to_good = sum(
      predicted == "Good" &
        observed == "Good"
    ),

    # Number Borderline predicted Good
    n_borderline_to_good = sum(
      predicted == "Good" &
        observed == "Borderline"
    ),

    # Number Bad predicted Good
    n_bad_to_good = sum(
      predicted == "Good" &
        observed == "Bad"
    ),

    # Bad contamination among predicted Good
    bad_contamination = ifelse(
      n_pred_good > 0,
      100 * n_bad_to_good / n_pred_good,
      NA_real_
    ),

    .groups = "drop"
  )


# --- 18d. Display results --------------------------------------

cat("\n--- BRT BAD CONTAMINATION BY NOISE STATUS ---\n")

print(
  brt_contamination,
  n = Inf,
  width = Inf
)


# --- 18e. Create labels ----------------------------------------

brt_contamination <- brt_contamination |>
  mutate(

    percent_label = ifelse(
      is.na(bad_contamination),
      NA_character_,
      paste0(
        round(bad_contamination, 1),
        "%"
      )
    )
  )


# --- 18f. Plot Bad contamination -------------------------------

brt_contamination_plot <- ggplot(
  brt_contamination,
  aes(
    x = noise_status,
    y = bad_contamination,
    fill = noise_status
  )
) +

  geom_col(
    width = 0.65,
    na.rm = TRUE
  ) +

  # Percentage labels
  geom_text(
    aes(label = percent_label),
    vjust = -0.5,
    size = 5,
    na.rm = TRUE
  ) +

  # Default threshold on top
  # Optimized threshold on bottom
  facet_wrap(
    ~ threshold_method,
    ncol = 1
  ) +

  # Original figure colours
  scale_fill_manual(
    values = c(
      "Noise present" = "darkgreen",
      "No noise present" = "grey75"
    ),
    drop = FALSE
  ) +

  # Use same scale across panels
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, 20),
    expand = expansion(
      mult = c(0, 0.05)
    )
  ) +

  labs(
    x = "Amphibian/insect noise",
    y = "Bad contamination (%)",
    fill = NULL
  ) +

  theme_minimal(
    base_size = 15
  ) +

  theme(
    legend.position = "none",

    strip.text = element_text(
      size = 14,
      face = "bold"
    ),

    axis.title = element_text(
      size = 15
    ),

    axis.text = element_text(
      size = 13
    ),

    panel.grid.major.x = element_blank(),

    panel.grid.major.y = element_line(
      colour = "grey90"
    ),

    panel.grid.minor = element_blank(),

    panel.spacing = grid::unit(
      1.5,
      "lines"
    )
  )


# Display figure
print(brt_contamination_plot)


# --- 18g. Export figure ----------------------------------------

ggsave(
  filename = file.path(
    output_fig,
    "BRT_Bad_contamination_amphibian_insect.png"
  ),

  plot = brt_contamination_plot,

  width = 8,
  height = 8,
  units = "in",
  dpi = 600,
  bg = "white"
)


# --- 18h. Export summary ---------------------------------------

write.csv(
  brt_contamination,

  file = file.path(
    output_fig,
    "BRT_Bad_contamination_amphibian_insect.csv"
  ),

  row.names = FALSE
)

# --- 19. Save final model and all core diagnostics -------------
saveRDS(list(model = brt_final, predictors = brt_vars, scaled = FALSE,
             best_params = best_params, cv_results = cv_results,
             best_threshold = best_brt_cv, cv_threshold_results = brt_cv_thresholds,
             test_auc = auc_brt_final, test_brier = brier_brt_final,
             test_threshold_results = evaluate_threshold(p_test, obs_test, optimized_cut),
             comparison_brt = comparison_brt, comparison_cv = comparison_cv,
             bad_comparison = bad_comparison,
             bad_comparison_habitat = bad_comparison_habitat,
             site_error_rates = site_error_rates,
             variable_importance = var_imp, pdp_results = pdp_results),
        file.path("models/brt_tuned_results.rds"))
cat("\nCompleted. Results saved to: ", output_dir, "\n", sep = "")



###################
### Steve's code to read in file from URL


###### import data from the GitHub repository
# GitHub repository
repo <- "https://raw.githubusercontent.com/CWS-Prairie-MigBirds/ARU-noise-classifier/"

# RDS file URL
data_url <- paste0(
  repo,
  "main/data/complete_noise_dataset.rds"
)