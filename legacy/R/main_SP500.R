# Load libraries ----
library(quantmod)
library(dplyr)
library(ranger)
library(caret)
library(TTR)  # For technical indicators
library(fGarch)
library(PerformanceAnalytics)
library(depmixS4)
library(ggplot2)
library(scales)
library(patchwork)
library(tidyr)
library(reshape2)
library(xgboost)
library(keras)
library(tensorflow)
library(parallel)
library(doParallel)
library(foreach)
library(data.table)
library(xtable)
library(kernlab)
library(e1071)
library(openxlsx)
library(neuralnet)
library(pROC)
library(iml)
library(shapviz)
library(fastshap)

# Detect available cores and register them
num_cores <- detectCores() - 1
# cl <- makeCluster(num_cores)


# Yahoo-Data ----

symbol <- "^GSPC"

# Download data
data <- getSymbols(
  symbol,              # Yahoo Finance as the source
  src = "yahoo",
  from = "2000-01-01",
  to = "2025-04-30",     # End date (current date)
  auto.assign = FALSE     # Avoid auto-assigning to a variable name
)

# Run Augmented Dickey-Fuller Test
#adf.test(data$AMZN.Adjusted, alternative = "stationary")

# View the structure of the downloaded data
head(data)


raw_data <- data
data <- data$`GSPC.Adjusted` # Needs to be changed for different Asset
data$Volume <- raw_data$GSPC.Volume # Needs to be changed for different Asset
colnames(data) <- c("Adjusted", "Volume")

#new plot
# 1) Daten vorbereiten
AMZ_sub <- data["2000-01-01/2025-04-30"]
AMZ_df <- data.frame(
  Date      = index(AMZ_sub),
  Log_return     = diff(c(NA, log(as.numeric(AMZ_sub$Adjusted)))),
  Log_Volume    = log(ifelse(AMZ_sub$Volume == 0, dplyr::lag(as.numeric(AMZ_sub$Volume)), as.numeric(AMZ_sub$Volume))))
names(AMZ_df)[names(AMZ_df) == "Volume"] <- "Log_Volume"

AMZ_df$Split <- cut(
  AMZ_df$Date,
  breaks = as.Date(c("2000-01-03", "2015-12-31", "2019-12-31", "2025-04-29")),
  labels = c("Train", "Validation", "Test"),
  include.lowest = TRUE, right = TRUE
)
# 2) Gemeinsames Theme (wie gehabt)
my_gg <- theme_minimal(base_size = 16) +
  theme(
    panel.background = element_rect(fill = "grey90", color = NA),
    panel.grid.major = element_line(color = "white"),
    panel.grid.minor = element_blank(),
    axis.text        = element_text(size = 16, color = "grey20"),
    axis.title       = element_text(size = 16, color = "grey20"),
    plot.title       = element_text(size = 20, face = "bold", color = "grey20")
  )

# 3) Price-Plot
p_price <- ggplot(AMZ_df, aes(Date, Log_return, color=Split)) +
  geom_line(linewidth = 0.5) +
  labs(title = "Time Series Analysis of S&P 500's Log-Returns and Trading Volume", y = "Log-Returns", color = "Data Split") +
  scale_x_date(date_labels = "%Y", breaks = pretty_breaks(6)) +
  scale_color_manual(values = c("Train" = "#1976D2", "Validation" = "#FFA000", "Test" = "#C62828")) +
  my_gg + guides(color = guide_legend(override.aes = list(linewidth = 2)))

# 4) Volume-Plot (in Millionen)
p_vol <- ggplot(AMZ_df, aes(Date, Log_Volume, fill=Split)) +
  geom_col(width = 1, alpha = 1) +
  labs(y = "Log-Volume", fill = "Data Split") +
  scale_y_continuous(
    labels = comma_format(accuracy = 1),
    expand = expansion(mult = c(0, .05))
  ) +
  scale_x_date(date_labels = "%Y", breaks = pretty_breaks(6)) +
  scale_fill_manual(values = c(
    "Train" = "#1976D2",    # gleiche Farben wie beim Log-Return!
    "Validation"  = "#FFA000",
    "Test"  = "#C62828"
  )) +
  my_gg +
  theme(
    axis.title.x = element_blank(),
    axis.text.x  = element_text(size = 16)
  )

# 5) Zusammensetzen und Volumen-Panel etwas höher geben
final_plot <- p_price / p_vol + plot_layout(heights = c(3, 1.7))
final_plot
png(
  filename = paste("SP500/SP500_Time_Series_Analysis.png", sep = "/"),
  width    = 1600,   # Pixel – mach’s ruhig noch größer
  height   = 900,
  res      = 150     # Auflösung – 150 oder 300 dpi
)
print(final_plot)
dev.off()

par(mfrow=c(2,2))
plot(data$Adjusted,col=1,main="Prices", cex.axis = 1.6)
plot(log(data$Adjusted),col=1,on=1,main="Log-prices", cex.axis = 1.6)
plot(diff(log(data$Adjusted)),col=1,on=1,main="Log-returns", cex.axis = 1.6)
#plot(log(raw_data$`AMZN.Volume`),col=1,on=1,main="Log-volumes", cex.axis = 1.6) # Needs to be changed per Asset

chartSeries(data,
            subset="2000-01::2025-04",
            theme=chartTheme("white"), cex.axis = 2
)

# Create Features -----
create_lags <- function(data, lags) {
  df <- data.frame(coredata(data))

  df <- df %>% dplyr::select(-Volume, -log.volume)

  for (i in 1:lags) {
    df[paste0("Lag_", i)] <- dplyr::lag(df$log.returns, i)
  }

  df$diff.log.volume.lag_1 <- dplyr::lag(df$diff.log.volume, 1)

  df <- na.omit(df)
  return(df)
}

# Data sets (train, eval, test) ----

# Convert to dataframe & ensure Date column exists
data <- as.data.frame(data)
data <- data %>%
  filter(
    !Volume %in% c(0, -Inf, Inf) & !is.na(Volume),
    !Adjusted %in% c(0, -Inf, Inf) & !is.na(Adjusted))
data <- as.xts(data)
data <- data.frame(Date = index(data), Adjusted = data$Adjusted, Volume = data$Volume)
rownames(data) <- NULL
head(data)


head(data, 10)
data$log.returns <- c(0, diff(log(data$Adjusted)))
data$log.volume <- log(ifelse(data$Volume == 0, dplyr::lag(as.numeric(data$Volume)), as.numeric(data$Volume)))
data$diff.log.volume <- c(0, diff(log(ifelse(data$Volume == 0, dplyr::lag(as.numeric(data$Volume)), as.numeric(data$Volume)))))

y.armagarch_11<-garchFit(~arma(1,1)+garch(2,2),data=subset(data, Date <= "2015-12-31")$log.returns,delta=2,include.delta=F,
                         include.mean=T, trace=F, cond.dist = "norm")
summary(y.armagarch_11)

# Function for Computing cond-vola out-of-sample
compute_sigma_t_out_of_sample_func_garch22 <- function(x_out, y.armagarch_11, x_in){
  # Extrahiere Parameter
  a1 <- y.armagarch_11@fit$coef["alpha1"]
  a2 <- y.armagarch_11@fit$coef["alpha2"]
  b1 <- y.armagarch_11@fit$coef["beta1"]
  b2 <- y.armagarch_11@fit$coef["beta2"]
  d <- y.armagarch_11@fit$coef["omega"]
  mu <- if ("mu" %in% names(y.armagarch_11@fit$coef)) y.armagarch_11@fit$coef["mu"] else 0
  # Initialisierung
  sigma_in <- y.armagarch_11@sigma.t
  resid_in <- y.armagarch_11@residuals
  # Die letzten 2 Werte für GARCH(2,2)
  last_sigmas <- tail(sigma_in, 2)
  last_resids <- tail(resid_in, 2)
  # Out-of-sample Residuen (x_out - mu)
  resid_out <- x_out - mu
  sigma_t <- rep(NA, length(x_out))
  # Initialisierung der ersten beiden Werte
  sigma_t[1] <- sqrt(d + b1 * last_sigmas[2]^2 + b2 * last_sigmas[1]^2 +
                       a1 * last_resids[2]^2 + a2 * last_resids[1]^2)
  if (length(x_out) >= 2) {
    sigma_t[2] <- sqrt(d + b1 * sigma_t[1]^2 + b2 * last_sigmas[2]^2 +
                         a1 * resid_out[1]^2 + a2 * last_resids[2]^2)
  }
  # Für weitere Werte: rekursiv weiterrechnen
  if (length(x_out) > 2) {
    for (i in 3:length(x_out)) {
      sigma_t[i] <- sqrt(
        d +
          b1 * sigma_t[i-1]^2 + b2 * sigma_t[i-2]^2 +
          a1 * resid_out[i-1]^2 + a2 * resid_out[i-2]^2
      )
    }
  }
  return(sigma_t)
}

sigma_t <- compute_sigma_t_out_of_sample_func_garch22(subset(data, Date > "2015-12-31")$log.returns,
                                                      y.armagarch_11, subset(data, Date <= "2015-12-31")$log.returns)
data$diff_sigma_t <- c(0, diff(c(y.armagarch_11@sigma.t, sigma_t)))

# Generate lags viel faches von 5 (Anz. Trading Days per Week)
anz_lags <- 10

data <- create_lags(data, lags = anz_lags)

# Identifiziere alle Lag-Spalten
lag_cols <- grep("Lag_", names(data), value = TRUE)

# Extrahiere die numerischen Werte der Lags
lag_numbers <- as.numeric(sub("Lag_", "", lag_cols))

# Bestimme die eindeutigen Vielfachen von 5
rolling_windows <- sort(unique(lag_numbers[lag_numbers %% 5 == 0]))

# Berechne die rollenden Mittelwerte für jedes Vielfache von 5
for (w in rolling_windows) {
  selected_cols <- lag_cols[lag_numbers <= w]  # Alle Lags bis zur aktuellen Fenstergröße
  data[[paste0("Roll.Mean_", w)]] <- rowMeans(data[, selected_cols], na.rm = TRUE)
}
# Ergebnis: data enthält nun Spalten wie "Roll.Mean_5", "Roll.Mean_10" etc.

#write.csv(data, "data_AMZN.csv", row.names = T)

#data$year <- as.factor(format(data$Date, "%y"))
data$month <- as.factor(format(data$Date, "%m"))
#data$calendarweek <- as.integer(format(data$Date, "%U"))
data$weekday <- as.factor(weekdays(data$Date))
#data$day <- as.integer(format(data$Date, "%d"))

write.csv(data, "SP500_Features.csv", row.names = F)

# Split Data
date_in<-"2015-12-31"
date_eval <- "2019-12-31"
# 2020-01-01 and greater for test set (out_sample)

# In-Sample-Daten: Bis zum definierten Datum
in_sample <- subset(data, Date <= date_in)
# Eval Daten
evaluation <- data %>%
  filter(Date > date_in & Date <= date_eval)
# Out-of-Sample-Daten: Ab dem nächsten Tag
out_sample <- subset(data, Date > date_eval)
tail(in_sample)
head(evaluation)
tail(evaluation)
head(out_sample) # Zeigt die ersten Zeilen des Out-of-Sample-Datensatzes

# ACF and PACF for lags
acf(in_sample$Adjusted)
pacf(in_sample$Adjusted)

train_set <- in_sample
train_set <- mutate_if(train_set, is.character, as.numeric)
train_set <- train_set %>% dplyr::select(-Adjusted, -diff.log.volume) #-Date,

eval_set <- evaluation
eval_set <- mutate_if(eval_set, is.character, as.numeric)
eval_set <- eval_set %>% dplyr::select(-Adjusted, -diff.log.volume)

test_set <- out_sample
test_set <- mutate_if(test_set, is.character, as.numeric)
test_set <- test_set %>% dplyr::select(-Adjusted, -diff.log.volume)

final_results_df <- data.frame(
  "Model" = "Buy-and-Hold",
  "Cumulative Log.-Return" = round(sum(test_set$log.returns), 3),
  "Sharpe Ratio" = round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3),
  "Max Drawdown" = round(maxDrawdown(xts(test_set$log.returns, order.by = test_set$Date)), 3),
  check.names = F)

final_results_df_costs <- data.frame(
  "Model" = "Buy-and-Hold",
  "Cumulative Log.-Return" = round(sum(test_set$log.returns - c(0.001, rep(0, length(test_set$log.returns)-1))), 3),
  "Sharpe Ratio" = round(SharpeRatio.annualized(xts(test_set$log.returns - c(0.001, rep(0, length(test_set$log.returns)-1)), order.by = test_set$Date), geometric = F)[1],3),
  "Max Drawdown" = round(maxDrawdown(xts(test_set$log.returns - c(0.001, rep(0, length(test_set$log.returns)-1)), order.by = test_set$Date)), 3),
  check.names = F)

appendix_results_df <- data.frame(
  "Model" = "Buy-and-Hold",
  "Cumulative Log.-Return" = round(sum(test_set$log.returns), 3),
  "Sharpe Ratio" = round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3),
  "Max Drawdown" = round(maxDrawdown(xts(test_set$log.returns, order.by = test_set$Date)), 3),
  check.names = F)


# Random Forest ----

# Define hyperparameters
mtry_values <- c(3, 5, 7)
min_node_size_values <- c(3, 5, 10)
split_rules <- c("variance", "extratrees", "maxstat")

# Initialize list to store models
models <- list()

# Train models using for-loops
set.seed(123)
model_id <- 1

for (mtry in mtry_values) {
  for (min_node_size in min_node_size_values) {
    for (splitrule in split_rules) {

      # Train individual model
      rf_model <- ranger(
        log.returns ~ .,
        data = train_set,
        num.trees = 1000,
        mtry = mtry,
        min.node.size = min_node_size,
        splitrule = splitrule,
        num.threads = detectCores() - 1,
        importance = "impurity",
        seed = 10
      )


      # Store model with its hyperparameters
      models[[model_id]] <- list(
        model = rf_model,
        params = list(mtry = mtry, min.node.size = min_node_size, splitrule = splitrule)
      )

      # Print progress
      cat("Trained Model", model_id, "- mtry:", mtry, "min.node.size:", min_node_size, "splitrule:", splitrule, "\n")

      model_id <- model_id + 1
    }
  }
}

# Example: Access the 3rd model
models[[3]]$model  # Random forest model
models[[3]]$params  # Hyperparameters used

# RF-Results ----

rf_result_df_eval <- data.frame(
  'Trading_strategy' = character(),
  'Log.returns.long.out' = list(),
  'Log.returns.long.short' = list(),
  'Cum._log.returns_long.out' = numeric(),
  "Cum._log.returns_long.short" = numeric(),
  'Sharpe_ratio_long.out' = numeric(),
  "Sharpe_ratio_long.short" = numeric(),
  'Max_drawdown_long.out' = numeric(),
  "Max_drawdown_long.short" = numeric(),
  "Accuracy" = numeric(),
  "Sensitivity" = numeric(),
  "Specificity" = numeric(),
  "Precision" = numeric(),
  "F1_Score" = numeric(),
  "AUC" = numeric(),
  "Model" = integer(),
  check.names = F)


# Wenn möglich Loop for Models


for (i in 1:length(models)){
  predictions <- predict(models[[i]]$model, eval_set %>% dplyr::select(-log.returns))

  return_lo <- eval_set$log.returns * ifelse(predictions$predictions < 0, 0, 1)
  return_ls <- eval_set$log.returns * ifelse(predictions$predictions < 0, -1, 1)

  return_lo_list <- as.data.frame(return_lo)
  return_ls_list <- as.data.frame(return_ls)

  return_lo <- xts(return_lo, order.by = eval_set$Date)
  return_ls <- xts(return_ls, order.by = eval_set$Date)

  # Confusion Matrix
  actual_class <- ifelse(eval_set$log.returns >= 0, "pos", "neg")
  pred_class   <- ifelse(predictions$predictions >= 0, "pos", "neg")
  cm <- table(actual = actual_class, pred = pred_class)
  TP <- cm["pos", "pos"]
  FP <- cm["neg", "pos"]
  FN <- cm["pos", "neg"]
  TN <- cm["neg", "neg"]
  accuracy <- (TP + TN) / sum(cm)
  sensitivity <- TP / (TP + FN)   # auch Recall genannt - True Positive Rate (für "pos")
  specificity <- TN / (TN + FP)   # True Negative Rate (für "neg")
  precision <- TP / (TP + FP)
  f1_score <- 2 * precision * sensitivity / (precision + sensitivity)
  roc_obj <- roc(ifelse(eval_set$log.returns >= 0, 1, 0), predictions$predictions, direction = "<")
  #plot(roc_obj, col = "darkorange", lwd = 2, main = paste("ROC Curve (AUC =", round(auc(roc_obj), 3), ")"))

  rf_result_df_eval <- rbind(rf_result_df_eval, data.frame(
    'Trading_strategy' = "Random Forest",
    'Log.returns.long.out' = I(list(return_lo_list)),
    'Log.returns.long.short' = I(list(return_ls_list)),
    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
    "Accuracy" = round(accuracy, 3),
    "Sensitivity" = round(sensitivity, 3),
    "Specificity" = round(specificity, 3),
    "Precision" = round(precision, 3),
    "F1_Score" = round(f1_score, 3),
    "AUC" = round(auc(roc_obj),3),
    "Model" = i
  ))
}

rf_result_df_eval$rank_sharpe_lo <- rank(-rf_result_df_eval$Sharpe_ratio_long.out, ties.method = "min")
rf_result_df_eval$rank_sharpe_ls <- rank(-rf_result_df_eval$Sharpe_ratio_long.short, ties.method = "min")
rf_result_df_eval$rank_accuracy <- rank(-rf_result_df_eval$Accuracy, ties.method = "min")
rf_result_df_eval$rank_auc <- rank(-rf_result_df_eval$AUC, ties.method = "min")
rf_result_df_eval$rank_total <- 0.5*rf_result_df_eval$rank_sharpe_lo + 0.5*rf_result_df_eval$rank_sharpe_ls + 0.8*rf_result_df_eval$rank_accuracy + 0.2*rf_result_df_eval$rank_auc


buyandhold <- data.frame(
  'Trading_strategy' = "Buy-and-hold",
  'Log.returns.long.out' = I(list(eval_set$log.returns)),
  'Log.returns.long.short' = I(list(eval_set$log.returns)),
  'Cum._log.returns_long.out' = round(sum(xts(eval_set$log.returns, order.by = eval_set$Date)),3),
  "Cum._log.returns_long.short" = round(sum(xts(eval_set$log.returns, order.by = eval_set$Date)),3),
  'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(xts(eval_set$log.returns, order.by = eval_set$Date), geometric = F)[1],3),
  "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(xts(eval_set$log.returns, order.by = eval_set$Date), geometric = F)[1],3),
  'Max_drawdown_long.out' = round(maxDrawdown(xts(eval_set$log.returns, order.by = eval_set$Date)),3),
  "Max_drawdown_long.short" = round(maxDrawdown(xts(eval_set$log.returns, order.by = eval_set$Date)),3),
  "Accuracy" = 0,
  "Sensitivity" = 0,
  "Specificity" = 0,
  "Precision" = 0,
  "F1_Score" = 0,
  "AUC" = 0,
  "Model" = 0,
  "rank_sharpe_lo" = NA,
  "rank_sharpe_ls" = NA,
  "rank_accuracy" = NA,
  "rank_auc" = NA,
  "rank_total" = NA,
  check.names = F)
rf_result_df_eval <- rbind(rf_result_df_eval, buyandhold)
rf_result_df_eval

top.models <- rf_result_df_eval %>%
  arrange((rank_total)) %>%
  slice_head(n = 4) %>%
  bind_rows(rf_result_df_eval %>% filter(Model == 0))
# %>% bind_rows(rf_result_df_eval %>% arrange(desc(Sharpe_ratio_long.short)) %>% slice_head(n = 2))

top.models

# Access best model
models[[6]]$model  # Random forest model
models[[6]]$params
models[[6]]$model$variable.importance

rf_lo <- top.models[1,2][[1]]
rf_ls <- top.models[4,3][[1]]

par(mfrow=c(1,1))
plot(cumsum(eval_set$log.returns), type = "l", col = "black", lwd = 1, xlab = "Time", ylab = "Log-Return", main = "Actual vs Predicted", ylim = c(-0.2,1.5))
lines(cumsum(rf_lo), col = "blue", lwd = 1)
lines(cumsum(rf_ls), col = "red", lwd = 1)
legend("topleft", legend = c("Actual", "Predicted long-out", "Predicted long-short"), col = c("black", "blue", "red"), lwd = 1)

predictions <- predict(models[[6]]$model, eval_set %>% dplyr::select(-log.returns))
plot(cumsum(eval_set$log.returns), type = "l", ylim = c(-0.5,1.5))
lines(cumsum(predictions$predictions), col="red")
table(ifelse(predictions$predictions < 0, 0, 1))


# Out of sample:
predictions <- predict(models[[6]]$model, test_set %>% dplyr::select(-log.returns))

return_lo <- xts(test_set$log.returns * ifelse(predictions$predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions$predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_RF_best_eval_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. RF Strategies", ylim = c(-0.5,0.8),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("Random Forest long or out"),
                           paste("Random Forest long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("RF long-out",
              "RF long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))


###### SAVE Best Model overall of AMZ (different for each asset!):
saveRDS(models[[6]]$model, file = "SP500/SP500_best_model.rds")
write.csv(return_ls, "SP500/SP500_returns_best_model.csv", row.names = FALSE)



#rf_result_df_test <- data.frame(
#  'Trading_strategy' = character(),
#  'Log.returns.long.out' = list(),
#  'Log.returns.long.short' = list(),
#  'Cum._log.returns_long.out' = numeric(),
#  "Cum._log.returns_long.short" = numeric(),
#  'Sharpe_ratio_long.out' = numeric(),
#  "Sharpe_ratio_long.short" = numeric(),
#  'Max_drawdown_long.out' = numeric(),
#  "Max_drawdown_long.short" = numeric(),
#  "Model" = integer(),
#  check.names = F)

#for (i in 1:length(models)){
#  predictions <- predict(models[[i]]$model, test_set %>% dplyr::select(-log.returns))
#
# return_lo <- test_set$log.returns * ifelse(predictions$predictions < 0, 0, 1)
#  return_ls <- test_set$log.returns * ifelse(predictions$predictions < 0, -1, 1)
#
#  return_lo_list <- as.data.frame(return_lo)
#  return_ls_list <- as.data.frame(return_ls)
#
#  return_lo <- xts(return_lo, order.by = test_set$Date)
#  return_ls <- xts(return_ls, order.by = test_set$Date)
#
#  rf_result_df_test <- rbind(rf_result_df_test, data.frame(
#    'Trading_strategy' = "Random Forest",
#    'Log.returns.long.out' = I(list(return_lo_list)),
#    'Log.returns.long.short' = I(list(return_ls_list)),
#    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
#    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
#    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
#    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
#    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
#    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
#    "Model" = i
#  ))
#}
#rf_result_df_test
#max(rf_result_df_test$Sharpe_ratio_long.out)
#mean(rf_result_df_test$Sharpe_ratio_long.out)
#max(rf_result_df_test$Sharpe_ratio_long.short)
#mean(rf_result_df_test$Sharpe_ratio_long.short)

# predictions-portfolio
predictions <- predict(models[[top.models$Model[1]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[2]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[3]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[4]]]$model, test_set %>% dplyr::select(-log.returns))$predictions

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_RF_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. RF Strategies", ylim = c(-0.5,0.8),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("Random Forest ensemble long or out"),
                           paste("Random Forest ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("RF ensemble long-out",
              "RF ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# predictions-portfolio weighted by rank_total
predictions <- predict(models[[top.models$Model[1]]]$model, test_set %>% dplyr::select(-log.returns))$predictions/top.models$rank_total[1]+
  predict(models[[top.models$Model[2]]]$model, test_set %>% dplyr::select(-log.returns))$predictions/top.models$rank_total[2]+
  predict(models[[top.models$Model[3]]]$model, test_set %>% dplyr::select(-log.returns))$predictions/top.models$rank_total[3]+
  predict(models[[top.models$Model[4]]]$model, test_set %>% dplyr::select(-log.returns))$predictions/top.models$rank_total[4]

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.return, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_RF_weighted_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. RF Strategies", ylim = c(-0.5,0.8),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-hold"),
                           paste("Random Forest weighted ensemble long or out"),
                           paste("Random Forest weighted ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("RF weighted ensemble long-out",
              "RF weighted ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# Best model + cost-scenario ----
"Achtung, model für predictions muss für jedes Asset/Model angepasst werden"
predictions <- predict(models[[top.models$Model[1]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[2]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[3]]]$model, test_set %>% dplyr::select(-log.returns))$predictions+
  predict(models[[top.models$Model[4]]]$model, test_set %>% dplyr::select(-log.returns))$predictions

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

"Bestes Modell in df übernehmen"
final_results_df <- rbind(final_results_df, data.frame(
  "Model" = c("Random Forest ensemble long-out",
              "Random Forest ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))


trading_fee <- 0.001

positions_lo <- ifelse(predictions < 0, 0, 1)
positions_ls <- ifelse(predictions < 0, -1, 1)

trade_signals_lo <- diff(c(0, positions_lo))
trade_signals_ls <- diff(c(0, positions_ls))

return_lo <- xts(test_set$log.returns * positions_lo - abs(trade_signals_lo) * trading_fee, order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * positions_ls - abs(trade_signals_ls) * trading_fee, order.by = test_set$Date)

round(sum(xts(test_set$log.returns - c(0.001, rep(0, length(test_set$log.returns)-1)), order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns - c(0.001, rep(0, length(test_set$log.returns)-1)), order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

final_results_df_costs <- rbind(final_results_df_costs, data.frame(
  "Model" = c("Random Forest ensemble long-out",
              "Random Forest ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# SHAP RF -----
# Data matrix (no target)
X <- test_set %>% dplyr::select(-log.returns)

# Define prediction function for fastshap
pred_fun <- function(object, newdata) {
  predict(object, data = newdata)$predictions
}

# Compute SHAP values using fastshap
set.seed(123)
shap_values <- fastshap::explain(
  object = models[[6]]$model,
  X = X,
  pred_wrapper = pred_fun,
  nsim = 100  # Number of permutations, increase for more precision
)


# Create shapviz object
sv <- shapviz(shap_values, X = X)

# Global feature importance plot
sv_importance(sv)

# Dependence plot for top feature (e.g., first ranked feature)
top_feature <- names(sort(colMeans(abs(shap_values)), decreasing = TRUE))[1]
sv_dependence(sv, top_feature)

# Beeswarm plot for full overview
png("SP500/SP500_RF_SHAP.png", width = 1600, height = 900, res=220)
sv_importance(sv, kind = "beeswarm") + ggtitle("S&P 500: SHAP values for RF-Model")
dev.off()



# XGBoost ----
NN_train_set <- train_set %>% dplyr::select(-Date)
NN_eval_set <- eval_set %>% dplyr::select(-Date)
NN_test_set <- test_set %>% dplyr::select(-Date)

NN_train_set_1 <- dummyVars(~., data = NN_train_set)
NN_train_set <- predict(NN_train_set_1, newdata = NN_train_set) %>% as.data.frame()
NN_train_set[16:32] <- NN_train_set[16:32]/1000 # Skala der dummy-Variabeln anpassen zu übrigen Daten

NN_eval_set_1 <- dummyVars(~., data = NN_eval_set)
NN_eval_set <- predict(NN_eval_set_1, newdata = NN_eval_set) %>% as.data.frame()
NN_eval_set[16:32] <- NN_eval_set[16:32]/1000 # Skala der dummy-Variabeln anpassen zu übrigen Daten

NN_test_set_1 <- dummyVars(~., data = NN_test_set)
NN_test_set <- predict(NN_test_set_1, newdata = NN_test_set) %>% as.data.frame()
NN_test_set[16:32] <- NN_test_set[16:32]/1000 # Skala der dummy-Variabeln anpassen zu übrigen Daten

x <- NN_train_set
y <- NN_eval_set
z <- NN_test_set

x$target <- ifelse(x$log.returns >= 0, 1, 0)
y$target <- ifelse(y$log.returns >= 0, 1, 0)
z$target <- ifelse(z$log.returns >= 0, 1, 0)

x %>%
  filter(if_any(everything(), ~ is.infinite(.x)))


dtrain <- xgb.DMatrix(data = as.matrix(x %>% dplyr::select(-log.returns, -target)), label = x$target)
deval  <- xgb.DMatrix(data = as.matrix(y %>% dplyr::select(-log.returns, -target)), label = y$target)
dtest  <- xgb.DMatrix(data = as.matrix(z %>% dplyr::select(-log.returns, -target)), label = z$target)

param_grid <- expand.grid(
  max_depth = c(3),
  eta = c(0.0001, 0.0005),
  subsample = c(1),
  colsample_bytree = c(0.5),
  min_child_weight = c(0.1, 0.5, 1, 5, 10, 15),
  gamma = c(4),
  lambda = c(0.5),
  alpha = c(0),
  seed = 10
)

results <- list()    # speichert einzelne Metriken
models <- list()    # speichert Modelle

# xgb-Results

xgb_result_df_eval <- data.frame(
  'Trading_strategy' = character(),
  'Log.returns.long.out' = list(),
  'Log.returns.long.short' = list(),
  'Cum._log.returns_long.out' = numeric(),
  "Cum._log.returns_long.short" = numeric(),
  'Sharpe_ratio_long.out' = numeric(),
  "Sharpe_ratio_long.short" = numeric(),
  'Max_drawdown_long.out' = numeric(),
  "Max_drawdown_long.short" = numeric(),
  "Accuracy" = numeric(),
  "Sensitivity" = numeric(),
  "Specificity" = numeric(),
  "Precision" = numeric(),
  "F1_Score" = numeric(),
  "AUC" = numeric(),
  "Model" = integer(),
  check.names = F)

set.seed(123)
# Loop over each hyperparameter combination
for (grid_id in 1:nrow(param_grid)) {
  params <- as.list(param_grid[grid_id, ])
  params$objective <- "binary:logistic"
  params$eval_metric <- c("auc", "logloss")
  params$scale_pos_weight <- 0.99

  cat(sprintf("Grid %d/%d", grid_id, nrow(param_grid)))

  # Train model
  model <- xgb.train(params = params,
                     data = dtrain,
                     nrounds = 500,
                     early_stopping_rounds = 50,
                     print_every_n = 50,
                     watchlist = list(val = deval),
                     nthread = parallel::detectCores() - 1)

  predictions <- predict(model, deval)
  pred_cl   <- ifelse(predictions > 0.5, 1, 0)

  #Calculate returns / Sharpe Ratios / metrics
  return_lo <- eval_set$log.returns * ifelse(predictions < 0.5, 0, 1)
  return_ls <- eval_set$log.returns * ifelse(predictions < 0.5, -1, 1)

  return_lo_list <- as.data.frame(return_lo)
  return_ls_list <- as.data.frame(return_ls)

  return_lo <- xts(return_lo, order.by = eval_set$Date)
  return_ls <- xts(return_ls, order.by = eval_set$Date)

  # Confusion Matrix
  actual_class <- ifelse(eval_set$log.returns >= 0, "pos", "neg")
  pred_class   <- ifelse(predictions >= 0.5, "pos", "neg")
  cm <- table(factor(actual_class, levels = c("neg", "pos")), factor(pred_class, levels = c("neg", "pos")))
  TP <- cm["pos", "pos"]
  FP <- cm["neg", "pos"]
  FN <- cm["pos", "neg"]
  TN <- cm["neg", "neg"]
  accuracy <- (TP + TN) / sum(cm)
  sensitivity <- TP / (TP + FN)   # auch Recall genannt - True Positive Rate (für "pos")
  specificity <- TN / (TN + FP)   # True Negative Rate (für "neg")
  precision <- TP / (TP + FP)
  f1_score <- 2 * precision * sensitivity / (precision + sensitivity)
  roc_obj <- roc(ifelse(eval_set$log.returns >= 0, 1, 0), predictions, direction = "<")

  xgb_result_df_eval <- rbind(xgb_result_df_eval, data.frame(
    'Trading_strategy' = "XGBoost",
    'Log.returns.long.out' = I(list(return_lo_list)),
    'Log.returns.long.short' = I(list(return_ls_list)),
    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
    "Accuracy" = round(accuracy, 3),
    "Sensitivity" = round(sensitivity, 3),
    "Specificity" = round(specificity, 3),
    "Precision" = round(precision, 3),
    "F1_Score" = round(f1_score, 3),
    "AUC" = round(auc(roc_obj),3),
    "Model" = grid_id
  ))

  # Save the trained model
  #model_filename <- sprintf("xgb_model_grid%d.rds", grid_id)
  #saveRDS(model, model_filename)
  models[[grid_id]] <- model
}

xgb_result_df_eval$rank_sharpe_lo <- rank(-xgb_result_df_eval$Sharpe_ratio_long.out, ties.method = "min")
xgb_result_df_eval$rank_sharpe_ls <- rank(-xgb_result_df_eval$Sharpe_ratio_long.short, ties.method = "min")
xgb_result_df_eval$rank_accuracy <- rank(-xgb_result_df_eval$Accuracy, ties.method = "min")
xgb_result_df_eval$rank_auc <- rank(-xgb_result_df_eval$AUC, ties.method = "min")
xgb_result_df_eval$rank_total <- 0.5*xgb_result_df_eval$rank_sharpe_lo + 0.5*xgb_result_df_eval$rank_sharpe_ls + 0.8*xgb_result_df_eval$rank_accuracy + 0.2*xgb_result_df_eval$rank_auc

xgb_result_df_eval <- rbind(xgb_result_df_eval, buyandhold)
xgb_result_df_eval

top.models <- xgb_result_df_eval %>%
  arrange((rank_total)) %>%
  slice_head(n = 4) %>%
  bind_rows(xgb_result_df_eval %>% filter(Model == 0))

top.models
xgb_predictions <- predict(models[[5]], deval)
pred_class <- ifelse(xgb_predictions > 0.5, 1, 0)
table(pred_class)

for (i in 1:12) {
  xgb_predictions <- predict(models[[i]], deval)
  pred_class <- ifelse(xgb_predictions > 0.5, 1, 0)
  print(table(pred_class))
}

importance_matrix <- xgb.importance(model = models[[5]])
xgb.plot.importance(importance_matrix)

xgb_predictions <- predict(models[[2]], dtest)
models[[5]]
return_lo <- xts(test_set$log.returns * ifelse(xgb_predictions < 0.5, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(xgb_predictions < 0.5, -1, 1), order.by = test_set$Date)

round(SharpeRatio.annualized(xts(test_set$log.return, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

# out of sample
# Plot Predictions
png("SP500/SP500_XGB_best_eval_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. XGBoost Strategies", ylim = c(-0.5,0.8),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("XGBoost long or out"),
                           paste("XGBoost long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("XGB long-out",
              "XGB long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

#xgb_result_df_test <- data.frame(
#  'Trading_strategy' = character(),
#  'Log.returns.long.out' = list(),
#  'Log.returns.long.short' = list(),
#  'Cum._log.returns_long.out' = numeric(),
#  "Cum._log.returns_long.short" = numeric(),
#  'Sharpe_ratio_long.out' = numeric(),
#  "Sharpe_ratio_long.short" = numeric(),
#  'Max_drawdown_long.out' = numeric(),
#  "Max_drawdown_long.short" = numeric(),
#  "Model" = integer(),
#  check.names = F)

#for (i in 1:length(models)){
#  predictions <- predict(models[[i]], dtest)
#
#  return_lo <- test_set$log.returns * ifelse(predictions < 0.5, 0, 1)
#  return_ls <- test_set$log.returns * ifelse(predictions < 0.5, -1, 1)
#
#  return_lo_list <- as.data.frame(return_lo)
#  return_ls_list <- as.data.frame(return_ls)
#
#  return_lo <- xts(return_lo, order.by = test_set$Date)
#  return_ls <- xts(return_ls, order.by = test_set$Date)
#
#  xgb_result_df_test <- rbind(xgb_result_df_test, data.frame(
#    'Trading_strategy' = "XGBoost",
#    'Log.returns.long.out' = I(list(return_lo_list)),
#    'Log.returns.long.short' = I(list(return_ls_list)),
#    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
#    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
#    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
#    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
#    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
#    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
#    "Model" = i
#  ))
#}
#xgb_result_df_test
#max(xgb_result_df_test$Sharpe_ratio_long.out)
#mean(xgb_result_df_test$Sharpe_ratio_long.out)
#max(xgb_result_df_test$Sharpe_ratio_long.short)
#mean(xgb_result_df_test$Sharpe_ratio_long.short)


# predictions-portfolio
predictions <- 1/4*(predict(models[[top.models$Model[1]]], dtest)+
                      predict(models[[top.models$Model[2]]], dtest)+
                      predict(models[[top.models$Model[3]]], dtest)+
                      predict(models[[top.models$Model[4]]], dtest))

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0.5, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0.5, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_XGB_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. XGBoost Strategies", ylim = c(-0.5,1.0),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("XGBoost ensemble long or out"),
                           paste("XGBoost ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("XGB ensemble long-out",
              "XGB ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# predictions-portfolio weighted by rank_total
weights <- 1 / top.models$rank_total[1:4]
weights <- weights / sum(weights)  # normieren auf Summe von 1
predictions <- predict(models[[top.models$Model[1]]], dtest)*weights[1]+
  predict(models[[top.models$Model[2]]], dtest)*weights[2]+
  predict(models[[top.models$Model[3]]], dtest)*weights[3]+
  predict(models[[top.models$Model[4]]], dtest)*weights[4]

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0.5, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0.5, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.return, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_XGB_weighted_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. XGBoost Strategies", ylim = c(-0.5,1),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-hold"),
                           paste("XGBoost weighted ensemble long or out"),
                           paste("XGBoost weighted ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("XGB weighted ensemble long-out",
              "XGB weighted ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# cost-scenario ----
"Achtung, model für predictions muss für jedes Asset/Model angepasst werden"

weights <- 1 / top.models$rank_total[1:4]
weights <- weights / sum(weights)  # normieren auf Summe von 1
predictions <- 1/4*(predict(models[[top.models$Model[1]]], dtest)+
                      predict(models[[top.models$Model[2]]], dtest)+
                      predict(models[[top.models$Model[3]]], dtest)+
                      predict(models[[top.models$Model[4]]], dtest))

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0.5, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0.5, -1, 1), order.by = test_set$Date)

"Bestes Modell in df übernehmen"
final_results_df <- rbind(final_results_df, data.frame(
  "Model" = c("XGBoost ensemble long-out",
              "XGBoost ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

trading_fee <- 0.001

positions_lo <- ifelse(predictions < 0.5, 0, 1)
positions_ls <- ifelse(predictions < 0.5, -1, 1)

trade_signals_lo <- diff(c(0, positions_lo))
trade_signals_ls <- diff(c(0, positions_ls))

return_lo <- xts(test_set$log.returns * positions_lo - abs(trade_signals_lo) * trading_fee, order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * positions_ls - abs(trade_signals_ls) * trading_fee, order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

final_results_df_costs <- rbind(final_results_df_costs, data.frame(
  "Model" = c("XGBoost ensemble long-out",
              "XGBoost ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))


# SHAP XGB ----
# Provide the X matrix you want SHAP values for (here, eval set)
X_eval <- as.matrix(z %>% dplyr::select(-log.returns, -target))

# Create shapviz object for model 2
sv <- shapviz(models[[5]], X_pred = X_eval)

# Beeswarm plot (SHAP distribution per feature)
png("SP500/SP500_XGB_SHAP.png", width = 1600, height = 900, res=220)
sv_importance(sv, kind = "beeswarm") +
  ggtitle("S&P 500: SHAP values for XGB-Model")
dev.off()


# SVM ----

# Prepare training and evaluation data
x_train <- NN_train_set %>% dplyr::select(-log.returns)
y_train <- NN_train_set$log.returns

x_eval <- NN_eval_set %>% dplyr::select(-log.returns)
y_eval <- NN_eval_set$log.returns

x_test <- NN_test_set %>% dplyr::select(-log.returns)


# Define the grid of hyperparameters
cost_values <- c(0.01, 0.1, 1)
gamma_values <- c(1/50, 0.1, 0.5)
epsilon_values <- c(0.7, 0.8, 0.9, 0.95)#0.001, 0.1, 0.5

param_grid <- expand.grid(
  cost = cost_values,
  gamma = gamma_values,
  epsilon = epsilon_values
)

models <- list()
svm_result_df_eval <- data.frame(
  'Trading_strategy' = character(),
  'Log.returns.long.out' = list(),
  'Log.returns.long.short' = list(),
  'Cum._log.returns_long.out' = numeric(),
  "Cum._log.returns_long.short" = numeric(),
  'Sharpe_ratio_long.out' = numeric(),
  "Sharpe_ratio_long.short" = numeric(),
  'Max_drawdown_long.out' = numeric(),
  "Max_drawdown_long.short" = numeric(),
  "Accuracy" = numeric(),
  "Sensitivity" = numeric(),
  "Specificity" = numeric(),
  "Precision" = numeric(),
  "F1_Score" = numeric(),
  "AUC" = numeric(),
  "Model" = integer(),
  check.names = F)

set.seed(123)
# Loop over each hyperparameter combination
for (grid_id in 1:nrow(param_grid)) {
  params <- param_grid[grid_id, ]

  cat(sprintf("Grid %d/%d", grid_id, nrow(param_grid)))

  # Train model
  model <- svm(
    x = x_train,
    y = y_train,
    type = "eps-regression",
    kernel = "radial",
    cost = params$cost,
    gamma = params$gamma,
    epsilon = params$epsilon,
    scale = TRUE
  )

  predictions <- predict(model, x_eval)
  pred_cl   <- ifelse(predictions < 0, 0, 1)

  #Calculate returns / Sharpe Ratios / metrics
  return_lo <- eval_set$log.returns * ifelse(predictions < 0, 0, 1)
  return_ls <- eval_set$log.returns * ifelse(predictions < 0, -1, 1)

  return_lo_list <- as.data.frame(return_lo)
  return_ls_list <- as.data.frame(return_ls)

  return_lo <- xts(return_lo, order.by = eval_set$Date)
  return_ls <- xts(return_ls, order.by = eval_set$Date)

  # Confusion Matrix
  actual_class <- ifelse(eval_set$log.returns >= 0, "pos", "neg")
  pred_class   <- ifelse(predictions >= 0, "pos", "neg")
  cm <- table(factor(actual_class, levels = c("neg", "pos")), factor(pred_class, levels = c("neg", "pos")))
  TP <- cm["pos", "pos"]
  FP <- cm["neg", "pos"]
  FN <- cm["pos", "neg"]
  TN <- cm["neg", "neg"]
  accuracy <- (TP + TN) / sum(cm)
  sensitivity <- TP / (TP + FN)   # auch Recall genannt - True Positive Rate (für "pos")
  specificity <- TN / (TN + FP)   # True Negative Rate (für "neg")
  precision <- TP / (TP + FP)
  f1_score <- 2 * precision * sensitivity / (precision + sensitivity)
  roc_obj <- roc(ifelse(eval_set$log.returns >= 0, 1, 0), predictions, direction = "<")

  svm_result_df_eval <- rbind(svm_result_df_eval, data.frame(
    'Trading_strategy' = "SVM",
    'Log.returns.long.out' = I(list(return_lo_list)),
    'Log.returns.long.short' = I(list(return_ls_list)),
    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
    "Accuracy" = round(accuracy, 3),
    "Sensitivity" = round(sensitivity, 3),
    "Specificity" = round(specificity, 3),
    "Precision" = round(precision, 3),
    "F1_Score" = round(f1_score, 3),
    "AUC" = round(auc(roc_obj),3),
    "Model" = grid_id
  ))

  # Save the trained model
  #model_filename <- sprintf("svm_model_grid%d.rds", grid_id)
  #saveRDS(model, model_filename)
  models[[grid_id]] <- model
}

svm_result_df_eval$rank_sharpe_lo <- rank(-svm_result_df_eval$Sharpe_ratio_long.out, ties.method = "min")
svm_result_df_eval$rank_sharpe_ls <- rank(-svm_result_df_eval$Sharpe_ratio_long.short, ties.method = "min")
svm_result_df_eval$rank_accuracy <- rank(-svm_result_df_eval$Accuracy, ties.method = "min")
svm_result_df_eval$rank_auc <- rank(-svm_result_df_eval$AUC, ties.method = "min")
svm_result_df_eval$rank_total <- 0.5*svm_result_df_eval$rank_sharpe_lo + 0.5*svm_result_df_eval$rank_sharpe_ls + 0.8*svm_result_df_eval$rank_accuracy + 0.2*svm_result_df_eval$rank_auc

svm_result_df_eval <- rbind(svm_result_df_eval, buyandhold)
svm_result_df_eval

top.models <- svm_result_df_eval %>%
  arrange((rank_total)) %>%
  slice_head(n = 4) %>%
  bind_rows(svm_result_df_eval %>% filter(Model == 0))

top.models
svm_predictions <- predict(models[[7]], x_eval)
pred_class <- ifelse(svm_predictions < 0, 0, 1)
table(pred_class)

svm_predictions <- predict(models[[7]], x_test)

return_lo <- xts(test_set$log.returns * ifelse(svm_predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(svm_predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

# out of sample
# Plot Predictions
png("SP500/SP500_SVM_best_eval_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. SVM Strategies", ylim = c(-0.5,1),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("SVM long or out"),
                           paste("SVM long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("SVM long-out",
              "SVM long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))


#svm_result_df_test <- data.frame(
#  'Trading_strategy' = character(),
#  'Log.returns.long.out' = list(),
#  'Log.returns.long.short' = list(),
#  'Cum._log.returns_long.out' = numeric(),
#  "Cum._log.returns_long.short" = numeric(),
#  'Sharpe_ratio_long.out' = numeric(),
#  "Sharpe_ratio_long.short" = numeric(),
#  'Max_drawdown_long.out' = numeric(),
#  "Max_drawdown_long.short" = numeric(),
#  "Model" = integer(),
#  check.names = F)

#for (i in 1:length(models)){
#  predictions <- predict(models[[i]], x_test)
#
#  return_lo <- test_set$log.returns * ifelse(predictions < 0, 0, 1)
#  return_ls <- test_set$log.returns * ifelse(predictions < 0, -1, 1)
#
#  return_lo_list <- as.data.frame(return_lo)
#  return_ls_list <- as.data.frame(return_ls)
#
#  return_lo <- xts(return_lo, order.by = test_set$Date)
#  return_ls <- xts(return_ls, order.by = test_set$Date)
#
#  svm_result_df_test <- rbind(svm_result_df_test, data.frame(
#    'Trading_strategy' = "SVM",
#    'Log.returns.long.out' = I(list(return_lo_list)),
#    'Log.returns.long.short' = I(list(return_ls_list)),
#    'Cum._log.returns_long.out' = round(sum(return_lo), 3),
#    "Cum._log.returns_long.short" = round(sum(return_ls), 3),
#    'Sharpe_ratio_long.out' = round(SharpeRatio.annualized(return_lo, geometric = F)[1],3), #round(mean(return_lo) / sd(return_lo), 3),
#    "Sharpe_ratio_long.short" = round(SharpeRatio.annualized(return_ls, geometric = F)[1], 3), #round(mean(return_ls) / sd(return_ls),3),
#    'Max_drawdown_long.out' = round(maxDrawdown(return_lo), 3),
#    "Max_drawdown_long.short" = round(maxDrawdown(return_ls), 3),
#    "Model" = i
#  ))
#}
#svm_result_df_test
#max(svm_result_df_test$Sharpe_ratio_long.out)
#mean(svm_result_df_test$Sharpe_ratio_long.out)
#max(svm_result_df_test$Sharpe_ratio_long.short)
#mean(svm_result_df_test$Sharpe_ratio_long.short)

# predictions-portfolio
predictions <- predict(models[[top.models$Model[1]]], x_test)+
  predict(models[[top.models$Model[2]]], x_test)+
  predict(models[[top.models$Model[3]]], x_test)+
  predict(models[[top.models$Model[4]]], x_test)

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_SVM_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. SVM Strategies", ylim = c(-0.5,0.8),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-Hold"),
                           paste("SVM ensemble long or out"),
                           paste("SVM ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("SVM ensemble long-out",
              "SVM ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# predictions-portfolio weighted by rank_total
predictions <- predict(models[[top.models$Model[1]]], x_test)/top.models$rank_total[1]+
  predict(models[[top.models$Model[2]]], x_test)/top.models$rank_total[2]+
  predict(models[[top.models$Model[3]]], x_test)/top.models$rank_total[3]+
  predict(models[[top.models$Model[4]]], x_test)/top.models$rank_total[4]

return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.return, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

png("SP500/SP500_SVM_weighted_portfolio_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. SVM Strategies", ylim = c(-0.5,1),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(return_lo), col = "blue", lwd = 1)
lines(cumsum(return_ls), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-hold"),
                           paste("SVM weighted ensemble long or out"),
                           paste("SVM weighted ensemble long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("SVM weighted ensemble long-out",
              "SVM weighted ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# cost-scenario
"Achtung, model für predictions muss für jedes Asset/Model angepasst werden"
predictions <- predict(models[[top.models$Model[1]]], x_test)+
  predict(models[[top.models$Model[2]]], x_test)+
  predict(models[[top.models$Model[3]]], x_test)+
  predict(models[[top.models$Model[4]]], x_test)
return_lo <- xts(test_set$log.returns * ifelse(predictions < 0, 0, 1), order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * ifelse(predictions < 0, -1, 1), order.by = test_set$Date)

"Bestes Modell in df übernehmen"
final_results_df <- rbind(final_results_df, data.frame(
  "Model" = c("SVM ensemble long-out",
              "SVM ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

trading_fee <- 0.001

positions_lo <- ifelse(predictions < 0, 0, 1)
positions_ls <- ifelse(predictions < 0, -1, 1)

trade_signals_lo <- diff(c(0, positions_lo))
trade_signals_ls <- diff(c(0, positions_ls))

return_lo <- xts(test_set$log.returns * positions_lo - abs(trade_signals_lo) * trading_fee, order.by = test_set$Date)
return_ls <- xts(test_set$log.returns * positions_ls - abs(trade_signals_ls) * trading_fee, order.by = test_set$Date)

round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_lo),3)
round(sum(return_ls),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_ls, order.by = test_set$Date), geometric = F)[1],3)

final_results_df_costs <- rbind(final_results_df_costs, data.frame(
  "Model" = c("SVM ensemble long-out",
              "SVM ensemble long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_lo), 3),
                         round(sum(return_ls), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_ls, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_lo), 3),
                     round(maxDrawdown(return_ls), 3)),
  check.names = F))

# LPD SVM ----
# Select best SVM model (replace index if needed)
best_model <- models[[7]]

# Extract support vectors, coefficients, gamma
support_vectors <- best_model$SV
alphas <- best_model$coefs
rho <- best_model$rho
gamma <- best_model$gamma

# Prepare evaluation data (only features)
x_eval <- NN_test_set %>% dplyr::select(-log.returns)
dates_eval <- test_set$Date

# Initialize LPD matrix (rows: time, cols: features)
lpd_matrix <- matrix(0, nrow = nrow(x_eval), ncol = ncol(x_eval))
colnames(lpd_matrix) <- colnames(x_eval)

# Loop over evaluation points
for (t in 1:nrow(x_eval)) {
  x_t <- as.numeric(x_eval[t, ])

  # Loop over each feature
  for (j in 1:length(x_t)) {
    derivative_sum <- 0

    # Sum over support vectors
    for (i in 1:nrow(support_vectors)) {
      x_sv <- as.numeric(support_vectors[i, ])
      k_val <- exp(-gamma * sum((x_t - x_sv)^2))
      derivative_sum <- derivative_sum + alphas[i] * (-2 * gamma * (x_t[j] - x_sv[j]) * k_val)
    }

    lpd_matrix[t, j] <- derivative_sum
  }
}

# Convert to dataframe for plotting
lpd_df <- data.frame(Date = dates_eval, lpd_matrix)

# Reshape to long format
lpd_long <- lpd_df %>%
  pivot_longer(-Date, names_to = "Feature", values_to = "LPD")

# Plot all features in one combined plot
ggplot(lpd_long, aes(x = Date, y = LPD, color = Feature)) +
  geom_line(alpha = 0.7) +
  labs(title = "Approximate LPD over Time (SVM Kernel Model)",
       x = "Date", y = "Value",
       color = "Feature") +
  theme_minimal()

# Convert to dataframe
lpd_df <- data.frame(Date = dates_eval, lpd_matrix)

# Identify columns
month_cols <- grep("^month", names(lpd_df), value = TRUE)
weekday_cols <- grep("^weekday", names(lpd_df), value = TRUE)

# Calculate row-wise means
lpd_df <- lpd_df %>%
  mutate(
    month_mean = rowMeans(dplyr::select(., dplyr::all_of(month_cols)), na.rm = TRUE),
   weekday_mean = rowMeans(dplyr::select(., dplyr::all_of(weekday_cols)), na.rm = TRUE)
 )

# Remove original month and weekday columns
lpd_df_reduced <- lpd_df %>%
  dplyr::select(-dplyr::all_of(month_cols), -dplyr::all_of(weekday_cols))

# Reshape to long format
lpd_long <- lpd_df_reduced %>%
  pivot_longer(-Date, names_to = "Feature", values_to = "LPD")

# Compute mean LPD per feature for ordering
mean_values <- lpd_long %>%
  group_by(Feature) %>%
  summarize(mean_LPD = mean(LPD, na.rm = TRUE)) %>%
  arrange(desc(mean_LPD))

# Reorder factor levels based on mean
lpd_long$Feature <- factor(lpd_long$Feature, levels = mean_values$Feature)

# Plot with thicker lines and reordered legend
png("SP500/SP500_SVM_LPD.png", width = 1600, height = 950, res=220)
ggplot(lpd_long, aes(x = Date, y = LPD, color = Feature)) +
  geom_line(size = 0.8) +
  labs(title = "S&P 500: LPD for SVM-Model",
       x = "Date", y = "Value",
       color = "Feature") +
  theme_minimal() +
  guides(color = guide_legend(reverse = FALSE))+
  theme(panel.border = element_rect(colour = "black", fill=NA, size=1))
dev.off()


# SVM SHAP ----
# Prepare feature matrix (exclude target)
X_eval <- x_test

# Define prediction wrapper
pred_fun <- function(object, newdata) {
  predict(object, newdata)
}

# Compute SHAP values using fastshap
set.seed(123)
shap_values <- fastshap::explain(
 object = models[[7]],
 feature_names = colnames(X_eval),
  X = X_eval,
 pred_wrapper = pred_fun,
 nsim = 100  # number of permutations; increase for more precision
)

# Create shapviz object
sv <- shapviz(shap_values, X = X_eval)

# Plot beeswarm with title
png("SP500/SP500_SVM_SHAP.png", width = 1600, height = 900, res=220)
sv_importance(sv, kind = "beeswarm") +
  ggtitle("S&P 500: SHAP values for SVM-Model")
dev.off()



# Neural Net ----

source(paste(getwd(),"/R/neuralnet_functions.R",sep=""))
path.dat<-paste(getwd(),"/Data/",sep="")
path.results<-paste(getwd(),"/results/",sep="")
recompute_results<-T

x_train <- x_train_no_xts<- NN_train_set %>% dplyr::select(-log.returns)
x_train <- xts(x_train, order.by = train_set$Date)
y_train <- y_train_no_xts <- NN_train_set$log.returns
y_train <- xts(y_train, order.by = train_set$Date)
colnames(y_train) <- "log.returns"

x_eval <- x_eval_no_xts <- NN_eval_set %>% dplyr::select(-log.returns)
x_eval <- xts(x_eval, order.by = eval_set$Date)
y_eval <- y_eval_no_xts <- NN_eval_set$log.returns
y_eval <- xts(y_eval, order.by = eval_set$Date)
colnames(y_eval) <- "log.returns"

x_test <- x_test_no_xts <- NN_test_set %>% dplyr::select(-log.returns)
x_test <- xts(x_test, order.by = test_set$Date)
y_test <- y_test_no_xts <- NN_test_set$log.returns
y_test <- xts(y_test, order.by = test_set$Date)
colnames(y_test) <- "log.returns"

bh_in <- cumsum(y_train)
bh_out <- cumsum(y_eval)
bh_out2 <- cumsum(y_test)

# Settings
# Net architecture: one hidden with 100 neurons
neuron_vec <- c(50, 30) # best so far --> neuron_vec<-c(50, 30) last try c(128, 64, 32)
hidden_neurons<-neuron_vec
list_layer_size<-layer_size<-getLayerSize(x_train, y_train, hidden_neurons)
# Plot
n <- colnames(NN_train_set) # %>% dplyr::select(-Date)
# Model: target is current bitcoin, all other variables are explanatory
f <- as.formula(paste("log.returns ~", paste(n[!n %in% "log.returns"], collapse = " + ")))
set.seed(1)
#nn <- neuralnet(f,data=NN_train_set[1:200,],neuron_vec,linear.output=F)
#plot(nn,rep="best")

# Linear output
#   Sigmoid output would be a problem for unscald data which can be negative
#   Either use linear_output<-T (then the output neuron is linear) or atan_not_sigmoid<-T (atan function can be negative in conrast to sigmoid)
linear_output<-T
# Sigmoid activation
atan_not_sigmoid<-F


# Optimization settings
epochs<-100
learning_rate<-0.3
if (linear_output){
  learning_rate<-learning_rate/10}
#if (!atan_not_sigmoid)
#  learning_rate<-learning_rate*5
hyper_list<-list(epochs=epochs,learning_rate=learning_rate,linear_output=linear_output,atan_not_sigmoid=atan_not_sigmoid,neuron_vec=neuron_vec)


set.seed(1)

# Number of random nets (each setseed leads to another net)
anzsim<-20

# Train model
# No regularization
lambda<-0.

if (recompute_results){
  setseed<-2


  mplot_sign<-mplot_sign_lo<-mplot_prop<-mplot_prop_lo<-mplot_sign_reg<-mplot_prop_reg<-cumsum(y_test)
  out_mse<-out_reg_all<-NULL
  pb <- txtProgressBar(min = 1, max = anzsim, style = 3)
  for (i in 1:anzsim)#i<-4
  {
    # Change seed for each pass-through
    setseed<-setseed+1

    compute_mse_original<-compute_net_func(x_train, y_train,x_test,y_test, hyper_list,lambda,setseed,layer_size)
    # Check convergence
    ts.plot(compute_mse_original$train_model$cost_hist)
    # trading performances out-of-sample
    updated_params<-compute_mse_original$train_model$updated_params

    # Out-of-sample output of optimized net: we supply x_test instead of x_train!
    fwd <- forwardPropagation(x_test, updated_params, layer_size,linear_output,atan_not_sigmoid)
    output<-as.double(fwd$A_list[[length(fwd$A_list)]])
    out_mse<-cbind(out_mse,output)
    # Out-of-sample trading performance: buy/sell next BTC (y_test) depending on sign of net-forecast (output)
    perf_sign<-as.double(y_test)*sign(output)
    # Cumulated performances of each random net
    mplot_sign<-cbind(mplot_sign,cumsum(perf_sign))
    length(mplot_sign)
    length(perf_sign)
    #Long or out (sign)
    perf_sign_lo<-as.double(y_test)*ifelse(output < 0, 0, 1)
    mplot_sign_lo<-cbind(mplot_sign_lo,cumsum(perf_sign_lo))

    # Second trading rule: buy more if output is stronger, i.e., position is proportional to normalized output
    perf_prop<-as.double(y_test)*output/mean(abs(output))
    # Cumulated performances of each random net
    mplot_prop<-cbind(mplot_prop,cumsum(perf_prop))
    #Long or out (prop)
    perf_prop_lo<-as.double(y_test)*ifelse(output < 0, 0, output)/mean(abs(output))
    mplot_prop_lo<-cbind(mplot_prop_lo,cumsum(perf_prop_lo))

    setTxtProgressBar(pb, i)
  }
  close(pb)
  save(mplot_sign,file=paste(path.results,"SP500_sign_trade_mse",sep=""))
  save(mplot_sign_lo,file=paste(path.results,"SP500_sign_lo_trade_mse",sep=""))
  save(mplot_prop,file=paste(path.results,"SP500_prop_trade_mse",sep=""))
  save(mplot_prop_lo,file=paste(path.results,"SP500_prop_lo_trade_mse",sep=""))
  save(out_mse,file=paste(path.results,"SP500_out_mse",sep=""))


} else{
  load(file=paste(path.results,"SP500_sign_trade_mse",sep=""))
  load(file=paste(path.results,"SP500_sign_lo_trade_mse",sep=""))
  load(file=paste(path.results,"SP500_prop_trade_mse",sep=""))
  load(file=paste(path.results,"SP500_prop_lo_trade_mse",sep=""))
  load(file=paste(path.results,"SP500_out_mse",sep=""))
}


# Plot out-of-sample performances of all random nets and compare with buy-and-hold (in black)
# First trading rule: based on sign of forecast
par(mfrow=c(1,1))
mplot<-as.matrix(mplot_sign)
colo<-rainbow(ncol(mplot))
plot(mplot[,1],main=paste("Log-Cum-Perf random nets ordinary MSE"),col=colo[1],type="l",axes=F,xlab="",ylab="",ylim=c(min(mplot),max(mplot)))
for (i in 2:ncol(mplot))
  lines(mplot[,i],col=colo[i])
lines(mplot[,1],col="black",lwd=4)
#  mtext(colnames(mplot)[1],line=-1,col=colo[1])
#  mtext(paste("Ideal lowpass with cutoff-length ",per_m,sep=""),line=-2,col=colo[3])
axis(1,at=1:nrow(mplot),labels=index(y_test))#length(index(data_obj$y_test))
axis(2)
box()

#sign long or out
par(mfrow=c(1,1))
mplot<-as.matrix(mplot_sign_lo)
colo<-rainbow(ncol(mplot))
plot(mplot[,1],main=paste("Log-Cum-Perf random nets ordinary MSE"),col=colo[1],type="l",axes=F,xlab="",ylab="",ylim=c(min(mplot),max(mplot)))
for (i in 2:ncol(mplot))
  lines(mplot[,i],col=colo[i])
lines(mplot[,1],col="black",lwd=4)
#  mtext(colnames(mplot)[1],line=-1,col=colo[1])
#  mtext(paste("Ideal lowpass with cutoff-length ",per_m,sep=""),line=-2,col=colo[3])
axis(1,at=1:nrow(mplot),labels=index(y_test))#length(index(data_obj$y_test))
axis(2)
box()



# Plot out-of-sample performances of all random nets and compare with buy-and-hold (in black)
# Second trading rule: based on sign and size/magnitude of forecast
par(mfrow=c(1,1))
mplot<-as.matrix(mplot_prop)
colo<-rainbow(ncol(mplot))
plot(mplot[,1],main=paste("Log-Cum-Perf random nets ordinary MSE2"),col=colo[1],type="l",axes=F,xlab="",ylab="",ylim=c(min(mplot),max(mplot)))
for (i in 2:ncol(mplot))
  lines(mplot[,i],col=colo[i])
lines(mplot[,1],col="black",lwd=4)
#  mtext(colnames(mplot)[1],line=-1,col=colo[1])
#  mtext(paste("Ideal lowpass with cutoff-length ",per_m,sep=""),line=-2,col=colo[3])
axis(1,at=1:nrow(mplot),labels=index(y_test))#length(index(data_obj$y_test))
axis(2)
box()

#prop long or out
par(mfrow=c(1,1))
mplot<-as.matrix(mplot_prop_lo)
colo<-rainbow(ncol(mplot))
plot(mplot[,1],main=paste("Log-Cum-Perf random nets ordinary MSE2"),col=colo[1],type="l",axes=F,xlab="",ylab="",ylim=c(min(mplot),max(mplot)))
for (i in 2:ncol(mplot))
  lines(mplot[,i],col=colo[i])
lines(mplot[,1],col="black",lwd=4)
#  mtext(colnames(mplot)[1],line=-1,col=colo[1])
#  mtext(paste("Ideal lowpass with cutoff-length ",per_m,sep=""),line=-2,col=colo[3])
axis(1,at=1:nrow(mplot),labels=index(y_test))#length(index(data_obj$y_test))
axis(2)
box()




# Aggregate performance (of all random nets):
perf_agg_sign_mse<-apply(mplot_sign[,-1],1,mean)
perf_agg_sign_mse_lo<-apply(mplot_sign_lo[,-1],1,mean)
perf_agg_prop_mse<-apply(mplot_prop[,-1],1,mean)
perf_agg_prop_mse_lo<-apply(mplot_prop_lo[,-1],1,mean)
mplot<-cbind(cumsum(as.double(y_test)),as.double(perf_agg_sign_mse),as.double(perf_agg_sign_mse_lo)
             ,as.double(perf_agg_prop_mse),as.double(perf_agg_prop_mse_lo))
par(mfrow=c(1,1))
plot(mplot[,1],main=paste("Aggregate performances sign-rule (over random nets)"),col="black",type="l",axes=F,xlab="",ylab="",ylim=c(min(mplot),max(mplot)))
lines(mplot[,2],col="blue")
lines(mplot[,3],col="green")
lines(mplot[,4],col="red")
lines(mplot[,5],col="violet")
mtext("Buy and hold",line=-1,col="black")
mtext("Sign long or short",line=-2,col="blue")
mtext("Sign long or out",line=-3,col="green")
mtext("Proportional long or short",line=-4,col="red")
mtext("Proportional long or out",line=-5,col="violet")
axis(1,at=1:nrow(mplot),labels=index(y_test))
axis(2)
box()

# Sharpe-ratio:
sharpe_mat<-sqrt(252)*matrix(c(mean(as.double(y_test))/sd(as.double(y_test)),
                               mean(diff(perf_agg_sign_mse),na.rm=T)/sd(diff(perf_agg_sign_mse),na.rm=T),
                               mean(diff(perf_agg_sign_mse_lo),na.rm=T)/sd(diff(perf_agg_sign_mse_lo),na.rm=T),
                               mean(diff(perf_agg_prop_mse),na.rm=T)/sd(diff(perf_agg_prop_mse),na.rm=T),
                               mean(diff(perf_agg_prop_mse_lo),na.rm=T)/sd(diff(perf_agg_prop_mse_lo),na.rm=T)),nrow=1)
colnames(sharpe_mat)<-c("Buy-and-hold","Sign long or short","Sign long or out","Proportional long or short","Proportional long or out")
sharpe_mat

SharpeRatio.annualized(y_test, geometric = F)[1]

# returns berechnen (sign)
diff_perf_agg_sign_mse <- xts(diff(c(0, perf_agg_sign_mse)), order.by = test_set$Date)
diff_perf_agg_sign_mse_lo <- xts(diff(c(0, perf_agg_sign_mse_lo)), order.by = test_set$Date)
write.csv(diff_perf_agg_sign_mse_lo, "Best_retrun_SP500.csv", row.names = FALSE)

png("SP500/SP500_NN_sign_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. NN Strategies", ylim = c(-0.5,1),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(diff_perf_agg_sign_mse_lo), col = "blue", lwd = 1)
lines(cumsum(diff_perf_agg_sign_mse), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-hold"),
                           paste("Neural Network signum long or out"),
                           paste("Neural Network signum long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("NN signum long-out",
              "NN signum long-short"),
  "Cumulative Log.-Return" = c(round(sum(diff_perf_agg_sign_mse_lo), 3),
                         round(sum(diff_perf_agg_sign_mse), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(diff_perf_agg_sign_mse_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(diff_perf_agg_sign_mse, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(diff_perf_agg_sign_mse_lo), 3),
                     round(maxDrawdown(diff_perf_agg_sign_mse), 3)),
  check.names = F))

# returns berechnen (prop)
diff_perf_agg_prop_mse <- xts(diff(c(0, perf_agg_prop_mse)), order.by = test_set$Date)
diff_perf_agg_prop_mse_lo <- xts(diff(c(0, perf_agg_prop_mse_lo)), order.by = test_set$Date)


png("SP500/SP500_NN_prop_performance.png", width = 1600, height = 900, res=220)
plot(cumsum(xts(test_set$log.returns, order.by = test_set$Date)), type = "l", col = "black", lwd = 1, xlab = "Date",
     ylab = "Cumulative Log-Return", main = "SP500: Buy-and-Hold vs. NN Strategies", ylim = c(-0.8,1.5),
     major.ticks = "years", minor.ticks = TRUE, format.labels = "%Y")
lines(cumsum(diff_perf_agg_prop_mse_lo), col = "blue", lwd = 1)
lines(cumsum(diff_perf_agg_prop_mse), col = "red", lwd = 1)
addLegend("topleft",
          legend.names = c(paste("Buy-and-hold"),
                           paste("Neural Network proportional long or out"),
                           paste("Neural Network proportional long or short")),
          lty=c(1, 1, 1), lwd=c(3, 3, 3), bty="n",
          col=c("black", "blue","red"), cex=1)
mtext("Date", side = 1, line = 3, cex=1)
dev.off()

appendix_results_df <- rbind(appendix_results_df, data.frame(
  "Model" = c("NN proportional long-out",
              "NN proportional long-short"),
  "Cumulative Log.-Return" = c(round(sum(diff_perf_agg_prop_mse_lo), 3),
                         round(sum(diff_perf_agg_prop_mse), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(diff_perf_agg_prop_mse_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(diff_perf_agg_prop_mse, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(diff_perf_agg_prop_mse_lo), 3),
                     round(maxDrawdown(diff_perf_agg_prop_mse), 3)),
  check.names = F))


# cost-scenario
"Achtung, model für predictions muss für jedes Asset/Model angepasst werden"

"Bestes Modell in df übernehmen"
final_results_df <- rbind(final_results_df, data.frame(
  "Model" = c("NN signum long-out",
              "NN signum long-short"),
  "Cumulative Log.-Return" = c(round(sum(diff_perf_agg_sign_mse_lo), 3),
                         round(sum(diff_perf_agg_sign_mse), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(diff_perf_agg_sign_mse_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(diff_perf_agg_sign_mse, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(diff_perf_agg_sign_mse_lo), 3),
                     round(maxDrawdown(diff_perf_agg_sign_mse), 3)),
  check.names = F))
trading_fee <- 0.001

positions_sign <- ifelse(sign(diff_perf_agg_sign_mse) != sign(test_set$log.returns), -sign(test_set$log.returns), sign(test_set$log.returns))
positions_sign_lo <- ifelse(sign(diff_perf_agg_sign_mse_lo) != sign(test_set$log.returns), -sign(test_set$log.returns), sign(test_set$log.returns))
positions_sign_lo <- ifelse(positions_sign_lo < 0, 0, 1)

trade_signals_sign <- diff(c(0, positions_sign))
trade_signals_sign_lo <- diff(c(0, positions_sign_lo))

return_sign <- xts(diff_perf_agg_sign_mse - abs(trade_signals_sign) * trading_fee, order.by = test_set$Date)
return_sign_lo <- xts(diff_perf_agg_sign_mse_lo - abs(trade_signals_sign_lo) * trading_fee, order.by = test_set$Date)



round(sum(xts(test_set$log.returns, order.by = test_set$Date)),3)
round(sum(return_sign_lo),3)
round(sum(return_sign),3)

round(SharpeRatio.annualized(xts(test_set$log.returns, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_sign_lo, order.by = test_set$Date), geometric = F)[1],3)
round(SharpeRatio.annualized(xts(return_sign, order.by = test_set$Date), geometric = F)[1],3)

final_results_df_costs <- rbind(final_results_df_costs, data.frame(
  "Model" = c("NN signum long-out",
              "NN signum long-short"),
  "Cumulative Log.-Return" = c(round(sum(return_sign_lo), 3),
                         round(sum(return_sign), 3)),
  "Sharpe Ratio" = c(round(SharpeRatio.annualized(return_sign_lo, geometric = F)[1],3),
                     round(SharpeRatio.annualized(return_sign, geometric = F)[1],3)),
  "Max Drawdown" = c(round(maxDrawdown(return_sign_lo), 3),
                     round(maxDrawdown(return_sign), 3)),
  check.names = F))

# save data frames with results
write.csv(final_results_df, "SP500/final_results.csv", row.names = FALSE)
write.csv(final_results_df_costs, "SP500/final_costs_results.csv", row.names = FALSE)
write.csv(appendix_results_df, "SP500/appendix_results.csv", row.names = FALSE)

#latex-table
latex_table_final <- xtable(final_results_df, digits = 3)
print(latex_table_final, type = "latex", digits = 3)

latex_table_final_costs <- xtable(final_results_df_costs, digits = 3)
print(latex_table_final_costs, type = "latex", digits = 3)

latex_table_appendix <- xtable(appendix_results_df, digits = 3)
print(latex_table_appendix, type = "latex", digits = 3)



# LPD Neural Net ----
source(paste(getwd(),"/R/quantile_computation_for_risk_management_with LPD_QPD.R",sep=""))


# Train/Learn/Optimize
setseed<-10
set.seed(setseed)
if (recompute_results){
  # Use backpropagation
  train_model <- trainModel(x_train, y_train, hyper_list=hyper_list)
}
# Check convergence
par(mfrow=c(1,1))
ts.plot(train_model$cost_hist)
cost_simple_backprop<-train_model$cost_hist[length(train_model$cost_hist)]
# Retrieve optimized parameters
updated_params<-train_model$updated_params

# Compute LPD
# In-sample LPD
fwd_prop <- forwardPropagation(x_test, updated_params, layer_size,linear_output,atan_not_sigmoid)
cache<-fwd_prop
output<-fwd_prop$A_list[[length(fwd_prop$A_list)]]
# MSE of optimized net
cost <- computeCost(y_test, fwd_prop)
cost

# Compute exact LPD: always preferable to discrtete proxy!!!
LPD_obj<-LPD( cache, updated_params, list_layer_size,linear_output,atan_not_sigmoid)
in_sample_LPD_t<-LPD_obj$LPD_t

# Set-up LPD
LPD_t<-LPD_obj$LPD_t
ts.plot(LPD_t,col=rainbow(ncol(LPD_t)))

# Main LPD Plot ----


# Convert to data.frame if not already
LPD_df <- as.data.frame(LPD_t)

# Add Date column from rownames and convert to Date class
LPD_df$Date <- as.Date(rownames(LPD_df))

# Identify columns
month_cols <- grep("^month", names(LPD_df), value = TRUE)
weekday_cols <- grep("^weekday", names(LPD_df), value = TRUE)

# Calculate row-wise means
LPD_df <- LPD_df %>%
  mutate(
    month_mean = rowMeans(dplyr::select(., dplyr::all_of(month_cols)), na.rm = TRUE),
    weekday_mean = rowMeans(dplyr::select(., dplyr::all_of(weekday_cols)), na.rm = TRUE)
  )

# Remove the original month and weekday columns
LPD_df_reduced <- LPD_df %>%
  dplyr::select(-dplyr::all_of(month_cols), -dplyr::all_of(weekday_cols))

# Melt using Date instead of Time
LPD_long <- melt(LPD_df_reduced, id.vars = "Date")

# Compute mean per series for ordering
mean_values <- LPD_long %>%
  group_by(variable) %>%
  summarize(mean_value = mean(value, na.rm = TRUE)) %>%
  arrange(desc(mean_value))

# Reorder variable factor levels
LPD_long$variable <- factor(LPD_long$variable, levels = mean_values$variable)

# Plot using Date on x-axis
png("SP500/SP500_NN_LPD.png", width = 1600, height = 950, res=220)
ggplot(LPD_long, aes(x = Date, y = value, color = variable)) +
  geom_line(size = 1) +
  theme_minimal() +
  labs(title = "S&P 500: LPD for NN-Model", x = "Date", y = "Value", color = "Series") +
  guides(color = guide_legend(reverse = FALSE)) +
  theme(panel.border = element_rect(colour = "black", fill=NA, size=1))
dev.off()

# SHAP values----

custom_predict <- function(object, newdata) {
  fwd <- forwardPropagation(newdata, object, layer_size, linear_output, atan_not_sigmoid)
  as.vector(fwd$A_list[[length(fwd$A_list)]])
}

# Compute SHAP values
shap_values <- fastshap::explain(
  object = updated_params,
  X = as.data.frame(x_test_no_xts),
  pred_wrapper = custom_predict,
  nsim = 100
)
sv <- shapviz(shap_values, X = as.data.frame(x_test_no_xts))
png("SP500/SP500_NN_SHAP.png", width = 1600, height = 900, res=220)
sv_importance(sv, kind = "beeswarm") +
  ggtitle("S&P 500: SHAP values for NN-Model")
dev.off()









# Upper and lower quantiles
# Select explanatory
k<-7
# Market-exit once per week in the long-run
quantile_select<-1-1/5
# One month for determining rolling quantile
length_roll_quantile<-252
length_roll_quantile<-20
# Use absolute values of LPD
abs_LPD_t<-abs(LPD_t)
tail(abs_LPD_t)

LPD_quantile_obj<-generate_quantile_LPD_adjusted_performance_func(abs_LPD_t,k,y_train,quantile_select,length_roll_quantile,x_train)

# Dieser Part könnte man allenfalls noch separat für die wichtigste features machen
roll_quant_up<-LPD_quantile_obj$roll_quant_up
roll_quant_low<-LPD_quantile_obj$roll_quant_low
# Convert LPD into xts-object: can rely on 'better/nicer' plot
LPD_series<-matrix(abs_LPD_t[,k],ncol=1)
rownames(LPD_series)<-as.character(index(roll_quant_up))
LPD_series<-as.xts(LPD_series)
index(LPD_series)<-index(roll_quant_up)
mplot<-cbind(LPD_series,roll_quant_up,roll_quant_low)

# Xts is making its garbage: need to start plot outside of pdf environment...
colo<-rainbow(ncol(LPD_t))
plot(mplot,col=c(colo[k],"green","darkred"),lwd=1,main=paste("LPD[",k,"] and lower/upper ",round(quantile_select,2),"-quantiles for window-length ",length_roll_quantile,sep=""))
lines(mplot[,2],col="darkgreen",lwd=2)
lines(mplot[,3],col="darkred",lwd=2)


#--------------------------------------------------------------------

# Out-of-sample output of optimized net
fwd_prop <- forwardPropagation(x_test, updated_params, layer_size,linear_output,atan_not_sigmoid)
cache<-fwd_prop
output<-fwd_prop$A_list[[length(fwd_prop$A_list)]]
# MSE of optimized net out-sample (generally slightly larger than in-sample)
cost <- computeCost(y_test, fwd_prop)
cost

# Out-of-sample LPD
LPD_obj<-LPD( cache, updated_params, list_layer_size,linear_output,atan_not_sigmoid)

out_sample_LPD_t<-LPD_obj$LPD_t

# Set-up LPD
LPD_t<-LPD_t_single<-out_sample_LPD_t


################################################################################
################################################################################
# FINAL RM LPD ----



# Same as above but for all explanatories: lag1-lag6

if (recompute_results){
  mplot_all_dependence_list<-vector(mode="list")

  for (k in 1:ncol(LPD_t))
  {
    # Use absolute LPD
    abs_LPD_t<-abs(LPD_t)

    LPD_quantile_obj<-generate_quantile_LPD_adjusted_performance_func(abs_LPD_t,k,y_test,quantile_select,length_roll_quantile,x_test)

    mplot_all_xts<-LPD_quantile_obj$mplot_all_xts
    mplot_all_dependence_list[[k]]<-mplot_all_xts
    # RM Performances: lower and upper exceedances
  }
  save(mplot_all_dependence_list,file=paste(path.results,"mplot_all_dependence_list",sep=""))
} else{
  load(file=paste(path.results,"mplot_all_dependence_list",sep=""))

}

par(mfrow=c(2,3))
for (k in 1:ncol(LPD_t)){
  mplot_all_xts<-mplot_all_dependence_list[[k]]
  # RM Performances: lower and upper exceedances
  print(plot(cbind(mplot_all_xts[,1],mplot_all_xts[,2],mplot_all_xts[,3]),col=c("black","blue","red"),main=paste(colnames(NN_eval_set %>% dplyr::select(-log.returns))[k],sep="")),lwd=1)
}

#------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------
# R-code: LPD variance
# Train 10 different random nets
setseed<-10
set.seed(setseed)
anzsim<-15

if (recompute_results){
  train_model <- trainModel(x_train, as.matrix(y_train), hyper_list=hyper_list)

  fwd_prop <- forwardPropagation(x_train, updated_params, layer_size,linear_output,atan_not_sigmoid)
  cache<-fwd_prop
  updated_params<-train_model$updated_params

  # Out-of-sample output of optimized net
  fwd_prop <- forwardPropagation(x_test_no_xts, updated_params, layer_size,linear_output,atan_not_sigmoid)
  cache<-fwd_prop
  output<-cache$A_list[[length(cache$A_list)]]
  # Out-of-sample LPD
  LPD_obj<-LPD( cache, updated_params, list_layer_size,linear_output,atan_not_sigmoid)

  out_sample_LPD_t<-LPD_obj$LPD_t

  # Set-up LPD
  LPD_t<-out_sample_LPD_t
  LPD_array<-array(dim=c(anzsim+1,dim(LPD_t)))
  LPD_array[1,,]<-LPD_t

  for (i in 1:anzsim)
  {
    # Use backpropagation
    setseed<-setseed+1
    set.seed(setseed)

    train_model <- trainModel(x_train, as.matrix(y_train), hyper_list=hyper_list)

    updated_params<-train_model$updated_params

    # Out-of-sample output of optimized net
    fwd_prop <- forwardPropagation(x_test_no_xts, updated_params, layer_size,linear_output,atan_not_sigmoid)
    cache<-fwd_prop
    output<-cache$A_list[[length(cache$A_list)]]
    # Out-of-sample LPD
    LPD_obj<-LPD( cache, updated_params, list_layer_size,linear_output,atan_not_sigmoid)

    out_sample_LPD_t<-LPD_obj$LPD_t

    # Set-up LPD
    LPD_t<-out_sample_LPD_t

    LPD_array[1+i,,]<-LPD_t
  }
  save(LPD_array,file=paste(path.results,"random_lpd_out_sample_simple_net_rm_without_intercept",sep=""))

} else {
  load(file=paste(path.results,"random_lpd_out_sample_simple_net_rm_without_intercept",sep=""))

}

dim(LPD_array)

par(mfrow=c(2,3))
# LPD
for (k in 1:dim(LPD_array)[3]){
  ts.plot(t(LPD_array[,,k]),col=colo[k],main=paste(colnames(NN_eval_set %>% dplyr::select(-log.returns))[k],sep=""),lwd=1)
}
par(mfrow=c(2,3))
# Std of LPD
LPD_std<-NULL
for (k in 1:dim(LPD_array)[3]){
  std<-sqrt(apply(t(LPD_array[,,k]),1,var))
  LPD_std<-cbind(LPD_std,std)
  ts.plot(std,col=colo[k],ylab="",main=paste(colnames(NN_eval_set %>% dplyr::select(-log.returns))[k],sep=""))
  bh_plot<-as.double((bh_out-min(bh_out))/(max(bh_out)-min(bh_out))*(max(std)-min(std))+min(std))
  lines(bh_plot)

}

if (recompute_results){
  mplot_all_std_list<-vector(mode="list")

  for (k in 1:(ncol(LPD_std)))
  {
    LPD_quantile_obj<-generate_quantile_LPD_adjusted_performance_func(LPD_std,k,y_test,quantile_select,length_roll_quantile,x_test)

    mplot_all_xts<-LPD_quantile_obj$mplot_all_xts
    mplot_all_std_list[[k]]<-mplot_all_xts
    # RM Performances: lower and upper exceedances
  }
  save(mplot_all_std_list,file=paste(path.results,"mplot_all_std_list_without_intercept",sep=""))
} else{
  load(file=paste(path.results,"mplot_all_std_list_without_intercept",sep=""))

}

# Plot: exit markets if vola is large (red lines) vs. exit markets if vola is small (blue lines)
par(mfrow=c(2,3))
for (k in 1:(ncol(LPD_std)))
{
  mplot_all_xts<-mplot_all_std_list[[k]]
  # RM Performances: lower and upper exceedances
  print(plot(cbind(mplot_all_xts[,1],mplot_all_xts[,2],mplot_all_xts[,3]),col=c("black","blue","red"),main=paste(colnames(NN_eval_set %>% dplyr::select(-log.returns))[k],sep=""),lwd=1))
}




