# ==========================================
# PROJECT: Credit Risk Scoring Model
# AUTHOR: [Your Name]
# DATE: 2025
# ==========================================

# install libraries
install.packages("caret")
install.packages("ROCR")
install.packages ("corrplot") 

# 1. Load Libraries
library(tidyverse)  # Data manipulation
library(caret)      # Machine Learning workflow
library(ROCR)       # ROC Curves and AUC
library(corrplot)   # Correlation plots

# 2. Load Data
# Ensure the file is in your working directory or provide full path
credit_data <- read.csv("german_credit_data.csv")

# 3. Data Cleaning & Preprocessing
# The dataset often has a column 'Risk' (Good/Bad). We need to convert this to binary (0/1).
# Let's assume 'bad' = 1 (Default) and 'good' = 0 (Non-Default)
credit_data$Target <- ifelse(credit_data$Risk == "bad", 1, 0)
credit_data$Target <- as.factor(credit_data$Target)

# Drop the original text 'Risk' column and the 'Unnamed' index if present
credit_data <- credit_data %>% select(-Risk, -matches("X"))

# Handle Missing Values (Simple imputation for portfolio demonstration)
# Fills 'Saving accounts' and 'Checking account' NAs with 'unknown'
credit_data$Saving.accounts[is.na(credit_data$Saving.accounts)] <- "unknown"
credit_data$Checking.account[is.na(credit_data$Checking.account)] <- "unknown"

# Convert character columns to factors for the model
credit_data <- credit_data %>% mutate_if(is.character, as.factor)

# 4. Exploratory Data Analysis (EDA)
# Visualizing the Target Variable Distribution
ggplot(credit_data, aes(x = Target, fill = Target)) +
  geom_bar() +
  labs(title = "Distribution of Credit Risk", x = "Default (1) vs Non-Default (0)") +
  theme_minimal()

# 5. Split Data (Train/Test)
set.seed(123) # For reproducibility
index <- createDataPartition(credit_data$Target, p = 0.7, list = FALSE)
train_set <- credit_data[index, ]
test_set  <- credit_data[-index, ]

# 6. Build the Model (Logistic Regression)
# We use family = 'binomial' for binary classification
model_log <- glm(Target ~ ., data = train_set, family = "binomial")

# View significant variables (Look for *** stars in the output)
summary(model_log)

# 7. Predictions
# We predict probabilities, not just classes
predictions_prob <- predict(model_log, newdata = test_set, type = "response")

# Convert probabilities to binary class using a threshold (usually 0.5)
predictions_class <- ifelse(predictions_prob > 0.5, 1, 0)
predictions_class <- as.factor(predictions_class)

# 8. Evaluation
# Confusion Matrix
conf_matrix <- confusionMatrix(predictions_class, test_set$Target, positive = "1")
print(conf_matrix)

# ROC Curve & AUC (Area Under Curve)
pred_obj <- prediction(predictions_prob, test_set$Target)
perf <- performance(pred_obj, "tpr", "fpr")

# Plot ROC
plot(perf, col = "blue", main = "ROC Curve for Credit Scoring")
abline(a = 0, b = 1, lty = 2, col = "gray") # Random guess line

# Calculate AUC value
auc_value <- performance(pred_obj, measure = "auc")@y.values[[1]]
print(paste("AUC Score:", round(auc_value, 3)))