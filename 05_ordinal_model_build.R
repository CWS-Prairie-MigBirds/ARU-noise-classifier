## Model Building

##installing packages
install.packages("ordinal")
install.packages("bbmle")
install.packages("irr")
install.packages("caret")

##library
library(dplyr)
library(stringr)
library(ordinal)
library(performance)
library(bbmle)
library(irr)
library(caret)
library(broom)
library(tidyr)
library(ggplot2)
library(GGally)
library(brms)
library(pROC)


df <- readRDS("data/complete_noise_dataset.rds")

#############
#---01 Remove malfunctions and order factor ------------------------------------
#############

## filtering for only values of y,n ,b in columm acceptable and 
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

##split into 70% of property locations for grassland and 30% for testing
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

#############
#---03 Check correlations  ------------------------------------
#############

##correlogram for the combined 70% df

covs <- c("lowfreq_ratio", "rms",
          "bgn_bird_med", "bgn_bird_max", "bgn_low_med",
          "pow_bird_med", "pow_bird_max", "pow_low_med",
          "ent_bird_med", "ent_bird_max", "ent_low_med")

covs_70 <- df_70 |>
  select(all_of(covs))

corr_70 <- ggcorr(covs_70,
                      method = c("pairwise", "spearman"),
                      label = TRUE, label_size = 3, label_round = 2,
                      hjust = 0.9, layout.exp = 2,) +
  labs(title = "Correlogram of Covariates") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold")) 
corr_70


#############
#---04 Z-score training data ------------------------------------
#############

## z-transform noise covariates
## use mean and SD from training data to scale the test data
# 1. Compute parameters from training data
scaler <- preProcess(df_70, method = c("center", "scale"))

# 2. Apply to both sets (non-numeric columns are ignored automatically)
ordered_70 <- predict(scaler, df_70)
ordered_30  <- predict(scaler, df_30)

#3. Make sure site is a factor

ordered_70$site <- as.factor(ordered_70$site)
ordered_30$site <- as.factor(ordered_30$site)

#############
#---05 Test covariate subgroups from Ruido package ------------------------------------
#############

#### Build models for candidate variable subgroups and select which to retain to avoid inclusion of correlated variables

### entropy
ent1<-clmm(acceptable ~ ent_bird_med + (1|site), data = ordered_70)
ent2<-clmm(acceptable ~ ent_bird_max + (1|site), data = ordered_70)
ent3<-clmm(acceptable ~ ent_low_med + (1|site), data = ordered_70)
AICtab(ent1, ent2, ent3) ### retain only ent_low_med

### power
pow1<-clmm(acceptable ~ pow_bird_med + (1|site), data = ordered_70)
pow2<-clmm(acceptable ~ pow_bird_max + (1|site), data = ordered_70)
pow3<-clmm(acceptable ~ pow_low_med + (1|site), data = ordered_70)
AICtab(pow1, pow2, pow3) ### retain only pow_low_med

### bgn
bgn1<-clmm(acceptable ~ bgn_bird_med + (1|site), data = ordered_70)
bgn2<-clmm(acceptable ~ bgn_bird_max + (1|site), data = ordered_70)
bgn3<-clmm(acceptable ~ bgn_low_med + (1|site), data = ordered_70)
AICtab(bgn1, bgn2, bgn3) ### retain only bgn_bird_med


cor(ordered_70$lowfreq_ratio, ordered_70$rms,use = "pairwise.complete.obs")
plot(ordered_70$lowfreq_ratio, ordered_70$rms)

plot(ordered_70$bgn_bird_med, ordered_70$pow_low_med)
plot(ordered_70$ent_low_med, ordered_70$pow_low_med)

#############
#---06 Candidate model set  ------------------------------------
#############

##global main effects model
clm1<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + (1|site), data = ordered_70)

##checking for collinearity 

performance::check_collinearity(clm1)

##global model with all interactions

clm2<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med +
              lowfreq_ratio*rms  + 
              bgn_bird_med*pow_low_med +
              lowfreq_ratio*ent_low_med +
              (1|site), data = ordered_70)

##checking for collinearity 
performance::check_collinearity(clm2) ## does not converge?? VIF all 1.00

# additional candidate models

clm3<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + lowfreq_ratio*rms +(1|site), data = ordered_70)

clm4<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + lowfreq_ratio*ent_low_med +(1|site), data = ordered_70)

clm5<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + bgn_bird_med*pow_low_med +(1|site), data = ordered_70)

clm6<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + lowfreq_ratio*rms + lowfreq_ratio*ent_low_med +(1|site), data = ordered_70)

clm7<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + lowfreq_ratio*rms + bgn_bird_med*pow_low_med +(1|site), data = ordered_70)

clm8<- clmm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med +  lowfreq_ratio*ent_low_med + bgn_bird_med*pow_low_med +(1|site), data = ordered_70)


AICtab(clm1, clm2, clm3, clm4, clm5, clm6, clm7, clm8)

#### can we simplify the top model?
drop1(clm2)

#############
#---07 Full AIC Table  ------------------------------------
#############
##Candidate models
models <- list(clm1 = clm1, clm2 = clm2, clm3 = clm3, clm4 = clm4, clm5 = clm5,
               clm6 = clm6, clm7 = clm7, clm8 = clm8)

# Build model selection table
aic_tab <- data.frame(
  Model = names(models),
  K = sapply(models, function(x) attr(logLik(x), "df")),
  AIC = sapply(models, AIC)
)

# Rank models
aic_tab <- aic_tab[order(aic_tab$AIC), ]

# Delta AIC
aic_tab$Delta_AIC <- aic_tab$AIC - min(aic_tab$AIC)

# Akaike weights
aic_tab$Weight <- exp(-0.5 * aic_tab$Delta_AIC)
aic_tab$Weight <- aic_tab$Weight / sum(aic_tab$Weight)

# Cumulative weights
aic_tab$CumWt <- cumsum(aic_tab$Weight)

# Round for display
aic_tab$AIC <- round(aic_tab$AIC, 2)
aic_tab$Delta_AIC <- round(aic_tab$Delta_AIC, 2)
aic_tab$Weight <- round(aic_tab$Weight, 3)
aic_tab$CumWt <- round(aic_tab$CumWt, 3)

aic_tab

# Optional: print nicely
print(aic_tab, row.names = FALSE)

##analyzing models##
summary(clm6)
confint(clm6)

summary(clm2)
confint(clm2)


#############
#---08 TEST PROPORTIUONAL ODDS ASSUMPTION  ------------------------------------
#############

### fit the non- mixed version of clm2
clm2test<- clm(acceptable ~ lowfreq_ratio + rms + bgn_bird_med +  pow_low_med + ent_low_med + lowfreq_ratio:rms + lowfreq_ratio:ent_low_med + bgn_bird_med:pow_low_med , data = ordered_70)

nominal_test(clm2test) ### test proportional odds assumption

#############
#---09 Run clmm2 and brms models if test fails   ------------------------------------
#############

##rebuilding levels for site because i was getting an error saying i had less than 2 sites
ordered_70$site_id <- factor(as.character(ordered_70$site))

##confirming number of sites
nlevels(ordered_70$site_id)

##model
relaxed_clm2 <- clmm2(
  acceptable ~ rms + bgn_bird_med + pow_low_med + ent_low_med + lowfreq_ratio:rms + bgn_bird_med:pow_low_med,
  nominal = ~ lowfreq_ratio + lowfreq_ratio:ent_low_med,
  random = site_id,
  data = ordered_70,
  Hess = TRUE,
  control = clmm2.control(method = "ucminf")
)
summary(relaxed_clm2)


#############
#---10 SAVE THE TOP MODEL  ------------------------------------
#############

saveRDS(relaxed_clm2, "clm2.rds")


#############
#---11 Derive optimal thresholds  ------------------------------------
#############


##drop rows with missing predictors, so predictions and observed line up
loc_vars <- all.vars(eval(relaxed_clm2$call$location))[-1]

nom_vars <- all.vars(eval(relaxed_clm2$call$nominal))
vars <- unique(c("acceptable", loc_vars, nom_vars))

nd_70 <- ordered_70[complete.cases(ordered_70[, vars]), ]

#levels
lv <- c("Good", "Borderline", "Bad")

##actual observed categories scored by rater
obs_70 <- factor(
  nd_70$acceptable,
  levels = lv,
  ordered = TRUE
)

##predicted categories
probs_70 <- sapply(lv, function(lvl) nd_70 |>
  mutate(acceptable = factor(lvl, levels = lv, ordered = TRUE)) |>
  predict(relaxed_clm2, newdata = _)
  )
 
##highest probabilities in each category
default_70 <- factor(lv[max.col(probs_70, ties.method = "first")], levels = lv, ordered = TRUE)

##classifying
classify_two_threshold <- function(probs, good_cut, bad_cut) {
  pred <- rep(NA_character_, nrow(probs))
  pred[probs[, "Bad"] >= bad_cut] <- "Bad"
  pred[
    is.na(pred) &
      probs[, "Good"] >= good_cut ] <- "Good"
  pred[is.na(pred)] <- "Borderline"
   factor(pred, levels = c("Good", "Borderline", "Bad"), ordered = TRUE)
}

#creating threshold combinations
grid <- expand.grid(
  good_cut = seq(0.50, 0.95, by = 0.01),
  bad_cut = seq(0.05, 0.80, by = 0.01)
)

##evaluating every combination
results_train <- vector("list", nrow(grid))

for (i in seq_len(nrow(grid))) {
  
  pred <- classify_two_threshold(
    probs_70,
    good_cut = grid$good_cut[i],
    bad_cut = grid$bad_cut[i]
  )
  
  results_train[[i]] <- data.frame(
    good_cut = grid$good_cut[i],
    bad_cut = grid$bad_cut[i],
    kappa = irr::kappa2(
      data.frame(obs_70, pred),
      weight = "squared"
    )$value
  )
}

results_train <- do.call(rbind, results_train)

##finding optimal thresholds
best_train <- results_train[
  which.max(results_train$kappa),
]

##optimal thresholds##
best_train 

#############
#---12 Fitting model to test data  ------------------------------------
#############

nd_30 <- ordered_30[complete.cases(ordered_30[, vars]), ]

obs_30 <- factor(
  nd_30$acceptable,
  levels = lv,
  ordered = TRUE
)

probs_30 <- sapply(lv, function(lvl) nd_30 |>
                     mutate(acceptable = factor(lvl, levels = lv, ordered = TRUE)) |>
                     predict(relaxed_clm2, newdata = _)
)

default_30 <- factor(lv[max.col(probs_30, ties.method = "first")], levels = lv, ordered = TRUE)


##override with good and bad thresholds from optimizing thresholds best_train
good_cutoff <- 0.82
bad_cutoff <- 0.55

##classifying using thresholds
adjusted_30 <- classify_two_threshold(
  probs_30,
  good_cut = best_train$good_cut,
  bad_cut  = best_train$bad_cut
)

##converting back to ordered factor
default_30 <- factor(default_30, levels = lv, ordered = TRUE)  ##predicted categories without cutoff
adjusted_30     <- factor(adjusted_30,     levels = lv, ordered = TRUE) ##predicted categories with cutoff
observed   <- factor(nd_30$acceptable, levels = lv, ordered = TRUE) ##categories scored by rater

##creating confusion matrices
confusionMatrix(default_30, observed)   
confusionMatrix(adjusted_30, observed)    


## ROC curve ----------------------------------------------------------- 

###ROC curve testing good vs other###
#actual test outcomes scored from rater
actual_good <- ifelse(nd_30$acceptable == "Good", 1, 0)

#predicted probability of good
pred_good <- probs_30[, "Good"]

# ROC curve
roc_good <- roc(
  response = actual_good,
  predictor = pred_good
)

# AUC
auc(roc_good)

# Plot
plot(
  roc_good,
  col = "darkgreen",
  lwd = 2,
  main = paste(
    "Good vs Other ROC (AUC =",
    round(auc(roc_good), 3),
    ")"
  )
)

abline(a = 0, b = 1, lty = 2, col = "grey50")



##ROC curve testing borerline vs other##
actual_borderline <- ifelse(nd_30$acceptable == "Borderline", 1, 0)

#predicted probability of good
pred_borderline <- probs_30[, "Borderline"]

# ROC curve
roc_borderline <- roc(
  response = actual_borderline,
  predictor = pred_borderline
)

# AUC
auc(roc_borderline)

# Plot
plot(
  roc_borderline,
  col = "darkgreen",
  lwd = 2,
  main = paste(
    "Borderline vs Other ROC (AUC =",
    round(auc(roc_borderline), 3),
    ")"
  )
)

abline(a = 0, b = 1, lty = 2, col = "grey50")

##ROC curve testing bad vs other##
actual_bad <- ifelse(nd_30$acceptable == "Bad", 1, 0)

#predicted probability of good
pred_bad <- probs_30[, "Bad"]

# ROC curve
roc_bad <- roc(
  response = actual_bad,
  predictor = pred_bad
)

# AUC
auc(roc_bad)

# Plot
plot(
  roc_bad,
  col = "darkgreen",
  lwd = 2,
  main = paste(
    "Bad vs Other ROC (AUC =",
    round(auc(roc_bad), 3),
    ")"
  )
)

abline(a = 0, b = 1, lty = 2, col = "grey50")

##combined ROC curves##

png("combined_ROC_curves.png",
    width = 7, height = 7, units = "in", res = 300)

# Good ROC curve
plot(
  roc_good,
  col = "darkgreen",
  lwd = 2,
  legacy.axes = FALSE,
  xlab = "Specificity",
  ylab = "Sensitivity"
)

# Borderline ROC curve
lines(
  roc_borderline,
  col = "orange",
  lwd = 2
)

# Bad ROC curve
lines(
  roc_bad,
  col = "darkred",
  lwd = 2
)

# Random classification reference line
abline(a = 0, b = 1, lty = 2, col = "grey50")

# Legend with AUC values
legend(
  "bottomright",
  legend = c(
    paste0("Good (AUC = ", round(auc(roc_good), 3), ")"),
    paste0("Borderline (AUC = ", round(auc(roc_borderline), 3), ")"),
    paste0("Bad (AUC = ", round(auc(roc_bad), 3), ")")
  ),
  col = c("darkgreen", "orange", "darkred"),
  lwd = 2,
  cex = 0.85
)

dev.off()

## predicted probabilities ----------------------------------------------------------- 
lv <- c("Good", "Borderline", "Bad")
lf_labels <- c("Low (2.5%)", "Median", "High (97.5%)")

##unscaled mean and sd##
rms_mean <- mean(df_70$rms, na.rm = TRUE)   
rms_sd   <- sd(df_70$rms, na.rm = TRUE)

##predictors in the model without acceptable##
pred_vars <- setdiff(vars, "acceptable")

##three levels for lowfreq_ratio##
lf_vals <- quantile(nd_70$lowfreq_ratio, c(0.025, 0.5, 0.975), na.rm = TRUE)

##rms sequence (z-scored) from the 1st to the 99th percentile
rms_seq <- seq(quantile(nd_70$rms, 0.01, na.rm = TRUE),
               quantile(nd_70$rms, 0.99, na.rm = TRUE),
               length.out = 100)

##every rms value at each lowfreq_ratio level##
newdat <- expand.grid(rms = rms_seq, lowfreq_ratio = lf_vals)

##holding all other predictors at their median##
hold_vars <- setdiff(pred_vars, c("rms", "lowfreq_ratio"))
for (v in hold_vars) newdat[[v]] <- median(nd_70[[v]], na.rm = TRUE)

##legend labels##
newdat$lf_level <- factor(rep(lf_labels, each = length(rms_seq)), levels = lf_labels)

##probability of each category##
probs_grid <- sapply(lv, function(lvl) {
  nd <- newdat
  nd$acceptable <- factor(lvl, levels = lv, ordered = TRUE)
  predict(relaxed_clm2, newdata = nd)
})

##sanity check##
stopifnot(all(abs(rowSums(probs_grid) - 1) < 1e-6)) 

##reshaping the data to one prediction per category, with rms back-transformed##
plot_df <- bind_cols(newdat, as.data.frame(probs_grid)) |>
  pivot_longer(all_of(lv), names_to = "quality", values_to = "prob") |>
  mutate(quality = factor(quality, levels = lv),
         rms_orig = rms * rms_sd + rms_mean)

p_all <- ggplot(plot_df, aes(x = rms_orig, y = prob, colour = lf_level)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ quality, ncol = 1) +
  scale_colour_brewer(palette = "Set1") +
  labs(x = "rms", y = "Predicted probability", colour = "lowfreq_ratio") +
  theme_minimal()

p_all

ggsave("p_all.png", plot = p_all, width = 8, height = 6, units = "in", dpi = 300)



##table of misclassifications to determine whether amphibian_insect affects classification  ----------------------------------------------------------- 

##building the results table (DNC removed, only y and n kept)
res_30_f <- nd_30 |>
  mutate(
    observed  = factor(as.character(acceptable),  levels = lv),
    pred_base = factor(as.character(default_30),  levels = lv),
    pred_opt  = factor(as.character(adjusted_30), levels = lv),
    group     = tolower(trimws(as.character(amphibian_insect)))
  ) |>
  filter(group %in% c("y", "n"),
         !is.na(observed)) |>
  mutate(
    wrong_base = pred_base != observed,
    wrong_opt  = pred_opt  != observed
  )

##only keeping misclassifcations##
make_mis_tbl <- function(wrong_col, pred_col) {
  res_30_f |>
    filter(.data[[wrong_col]]) |>
    count(group, observed, pred = .data[[pred_col]]) |>
    pivot_wider(names_from = pred, values_from = n, values_fill = 0) |>
    arrange(group, observed)
}

mis_base <- make_mis_tbl("wrong_base", "pred_base")
mis_opt  <- make_mis_tbl("wrong_opt",  "pred_opt")

mis_base
mis_opt

write.csv(mis_base, "misclassified_baseline_by_group.csv", row.names = FALSE)
write.csv(mis_opt,  "misclassified_optimized_by_group.csv", row.names = FALSE)

##misclassifications in bar graph ----------------------------------------------------------- 

group_labs <- c(
  "n" = "n",
  "y" = "y"
)
pct_df <- res_30_f |>
  group_by(group, observed) |>
  summarise(n = n(),
            Baseline  = 100 * mean(wrong_base),
            Optimized = 100 * mean(wrong_opt),
            .groups = "drop") |>
  pivot_longer(c(Baseline, Optimized), names_to = "method", values_to = "pct") |>
  mutate(method   = factor(method, levels = c("Baseline", "Optimized")),
         group    = factor(group, levels = names(group_labs), labels = group_labs),
         observed = factor(observed, levels = lv))

p_pct <- ggplot(pct_df, aes(x = observed, y = pct, fill = method)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(aes(label = paste0(round(pct, 1), "%")),
            position = position_dodge(width = 0.8), vjust = -0.4, size = 3) +
  facet_wrap(~ group) +
  scale_fill_manual(values = c(Baseline = "grey60", Optimized = "darkgreen"), name = NULL) +
  scale_y_continuous(limits = c(0, 105), expand = c(0, 0)) +
  labs(x = "Rater score", y = "% misclassified") +
  theme_minimal() +
  theme(legend.position = "bottom")

p_pct

ggsave("misclassified_percent.png", p_pct, width = 8, height = 4.5, units = "in", dpi = 300)

##wilcoxon test ----------------------------------------------------------- 
##error direction##
res_30_f <- res_30_f |>
  mutate(
    obs_num = c(Bad = 1, Borderline = 2, Good = 3)[as.character(observed)],
    pred_num = c(Bad = 1, Borderline = 2, Good = 3)[as.character(pred_opt)],
    error_dir = pred_num - obs_num
  )

##test##
wilcox.test(error_dir ~ group, data = res_30_f)

##map of training and testing data -----------------------------------------------------------



##################################################################################
#################################################################################
#############################################################################
#### older code I moved down here for now



### Drop some of the highly correlated variables
##JMM: I HAVEN:T UPDATED THE OBJECTS IN THIS FIGURE

covs_70 <- df_70 |>
  select(all_of(covs))
covs_70<-covs_70[, !names(covs_70) %in% c("ent_bird_med", "ent_bird_max", "pow_bird_med", "pow_bird_max", "bgn_bird_max", "bgn_low_med")]

corr_70 <- ggcorr(covs_70,
                  method = c("pairwise", "spearman"),
                  label = TRUE, label_size = 3, label_round = 2,
                  hjust = 0.9, layout.exp = 2,) +
  labs(title = "Correlogram of Covariates") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold")) 
corr_70

