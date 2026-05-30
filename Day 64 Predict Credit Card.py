import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV # Grid = A table of settings you want to try (like Heat and Time) #Search = Trying every single combination in that table. # CV (Cross-Validation) = Checking the score of each try to make sure it's truly the best.

from sklearn.preprocessing import LabelEncoder     #Converting English words into numbers
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Set visualization style
sns.set_theme(style="whitegrid")

# ==========================================
# TASK 2 & 3: Load / Create Dataset & Preview
# ==========================================
print(" Creating and Previewing Credit Default Dataset")
np.random.seed(42)
n_customers = 400
data = {
    'Customer_ID': [f"CARD_{i}" for i in range(2000, 2000 + n_customers)],
    'Age': np.random.randint(21, 65, n_customers),
    'Income_K': np.random.uniform(20, 180, n_customers),
    'Credit_Limit_K': np.random.randint(5, 100, n_customers),
    'Education': np.random.choice(['Graduate', 'Undergrad', 'High School'], n_customers),
    'Marital_Status': np.random.choice(['Married', 'Single'], n_customers),
    'Missed_Payments_Count': np.random.randint(0, 6, n_customers)
}

df_credit = pd.DataFrame(data)
print("\n" + "="*40)
print("Data")
print("="*40  )
print(data) 


# Injecting artificial missing values into 'Income_K' to fulfill Task 4 & 5
df_credit.loc[df_credit.sample(frac=0.05, random_state=42).index, 'Income_K'] = np.nan

# Define clear default logic: high missed payments and low credit limit = higher default risk
base_risk = (df_credit['Missed_Payments_Count'] * 1.5) - (df_credit['Credit_Limit_K'] * 0.02) + np.random.normal(0, 1, n_customers)
df_credit['Default_Status'] = (base_risk > 1.0).astype(int)

print("\n [TASK 3] First 5 Rows of Credit Dataset:")
print(df_credit.head())

#==========================================
# TASK 4 & 5: Check & Fill Missing Values
# ==========================================
print("\n [TASK 4] Missing Values Count Before Imputation:")
print(df_credit.isnull().sum())

# Filling missing numerical income data with the column median
median_income = df_credit['Income_K'].median()
#df_credit['Income_K'].fillna(median_income, inplace=True)
df_credit['Income_K'] = df_credit['Income_K'].fillna(median_income) 
print(" [TASK 5] Missing numerical values filled using Median Imputation.")

# ==========================================
# TASK 6: Encode Categorical Variables
# ==========================================
# Transforming string columns into mathematical numbers
le_edu = LabelEncoder()
df_credit['Education'] = le_edu.fit_transform(df_credit['Education'])

le_mar = LabelEncoder()
df_credit['Marital_Status'] = le_mar.fit_transform(df_credit['Marital_Status'])
print(" [TASK 6] Categorical variables ('Education', 'Marital_Status') encoded.")

# ==========================================
# TASK 7 & 8: Split Dataset into Features, Target, Train & Test
# ==========================================
X = df_credit.drop(columns=['Customer_ID', 'Default_Status'])
y = df_credit['Default_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#=================================
# TASK 9, 10 & 11: Decision Tree Training & Evaluation
# ==========================================
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, y_pred_dt)
print("\n [TASK 11] Baseline Decision Tree Accuracy:", f"{dt_acc * 100:.2f}%")

# ==========================================
# TASK 12, 13 & 14: Random Forest Training & Evaluation
# ==========================================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

#  CRITICAL: Make sure this is spelled EXACTLY as 'rf_acc'
rf_acc = accuracy_score(y_test, y_pred_rf)
print(" [TASK 14] Random Forest (100 Trees) Accuracy:", f"{rf_acc * 100:.2f}%")

# ==========================================
# TASK 15: Compare DT vs RF Accuracy
# ==========================================
print("\n [TASK 15] Model Performance Comparison:")
print(f"Decision Tree Accuracy : {dt_acc * 100:.2f}%")
print(f"Random Forest Accuracy : {rf_acc * 100:.2f}%")  # Looks for rf_acc
print(f" Performance Delta  : {(rf_acc - dt_acc) * 100:.2f}% variance shift.") 

# ==========================================
# TASK 18: Hyperparameter Tuning via Grid Search
# ==========================================
print("\n⚙️ [TASK 18] Tuning Decision Tree Hyperparameters...")
param_grid = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_dt = grid_search.best_estimator_
tuned_dt_acc = accuracy_score(y_test, best_dt.predict(X_test))
print(f" Best Parameters Found: {grid_search.best_params_}")
print(f" Tuned Decision Tree Accuracy: {tuned_dt_acc * 100:.2f}%")

# ==========================================
# TASK 16: Plot Feature Importance for Random Forest
# ==========================================
importances = rf_model.feature_importances_
feature_names = X.columns
rf_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(9, 5))
sns.barplot(x=rf_importances.values, y=rf_importances.index, palette="viridis")
plt.title("TASK 16: Random Forest Risk Factor Feature Importance")
plt.xlabel("Importance Magnitude Score")
plt.ylabel("Risk Metric Feature")
plt.tight_layout()
plt.show()


# ==========================================
# TASK 17: Visualize Decision Tree Structure
# ==========================================
plt.figure(figsize=(15, 8))
plot_tree(best_dt, feature_names=list(feature_names), class_names=['No Default', 'Default'], filled=True, max_depth=2)
plt.title("TASK 17: Optimized Decision Tree Flow Chart (Pruned to Depth 2)")
plt.tight_layout()
plt.show()