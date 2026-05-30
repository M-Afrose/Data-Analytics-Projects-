import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# STEP 1: Generate & Preview Loan Dataset
# ==========================================
print("📥 Generating and Previewing Loan Approval Dataset...")
np.random.seed(7)
n_applicants = 500

data = {
    'Applicant_ID': [f"LN_{i}" for i in range(1000, 1000 + n_applicants)],
    'Credit_Score': np.random.randint(300, 850, n_applicants),
    'Annual_Income_K': np.random.randint(30, 200, n_applicants),
    'Loan_Amount_K': np.random.randint(10, 400, n_applicants),
    'Debt_To_Income_Ratio': np.random.uniform(0.1, 0.6, n_applicants)
}
df_loans = pd.DataFrame(data)

print(df_loans)

# Underlying Risk Logic for Simulation:
# Higher credit scores, high income, and low debt increase approval chances.
approval_score = (df_loans['Credit_Score'] * 0.6) + (df_loans['Annual_Income_K'] * 1.2) - (df_loans['Loan_Amount_K'] * 0.3) - (df_loans['Debt_To_Income_Ratio'] * 200)
df_loans['Loan_Status'] = (approval_score > 300).astype(int) # 1 = Approved, 0 = Rejected
print(approval_score)
print("\n First 5 Rows of Loan Application Dataset:")
print(df_loans.head())

# ==========================================
# STEP 2: Partition Data (Train / Test Split)
# ==========================================
X = df_loans.drop(columns=['Applicant_ID', 'Loan_Status'])
y = df_loans['Loan_Status']

# Reserving 20% of data to validate our models
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

# ==========================================
# STEP 3: Train & Evaluate Baseline Decision Tree
# ==========================================
dt_model = DecisionTreeClassifier(random_state=7)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, y_pred_dt)
print("\n Baseline Decision Tree Accuracy:", f"{dt_acc * 100:.2f}%")

# ==========================================
# STEP 4: Train & Evaluate Random Forest (100 Trees)
# ==========================================
rf_model = RandomForestClassifier(n_estimators=100, random_state=7)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, y_pred_rf)
print(" Random Forest (100 Trees) Accuracy:", f"{rf_acc * 100:.2f}%")

# ==========================================
# STEP 5: Hyperparameter Tuning via Grid Search
# ==========================================
print("\n Tuning Decision Tree to prevent overfitting...")
param_grid = {
    'max_depth': [3, 4, 5, 7],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=7), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_dt = grid_search.best_estimator_
tuned_dt_acc = accuracy_score(y_test, best_dt.predict(X_test))
print(f" Best Settings Found: {grid_search.best_params_}")
print(f" Tuned Decision Tree Accuracy: {tuned_dt_acc * 100:.2f}%")

# ==========================================
# STEP 6: Side-by-Side Performance Comparison Plot
# ==========================================
models = ['Baseline DT', 'Tuned DT', 'Random Forest']
accuracies = [dt_acc * 100, tuned_dt_acc * 100, rf_acc * 100]

plt.figure(figsize=(10, 5))
bars = plt.bar(models, accuracies, color=['#ffa07a', '#ff6347', '#4682b4'], width=0.5)
plt.ylabel('Accuracy Score (%)')
plt.title('Model Performance Comparison: Decision Tree vs. Random Forest')
plt.ylim(70, 100)

# Displaying numbers on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

