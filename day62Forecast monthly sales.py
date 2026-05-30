import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# 1. Load CSV dataset
df = pd.read_csv('monthly_sales.csv')

# 2. Preview dataset with head()
print("--- Head ---")
print(df.head())

# 3. Check data types with dtypes
print("\n--- Data Types ---")
print(df.dtypes)

# 4 & 5. Handle missing numerical & categorical values safely
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
print(num_cols)
print(df[col])

cat_cols = ['month'] # Manually specifying the text column to avoid Pandas warnings
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
print(cat_cols)
print(df[col])

# 16. Check correlation matrix for features
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix (Sales Features)')
plt.tight_layout()
plt.savefig('sales_correlation_matrix.png')
plt.show() # Pops it on your screen
plt.clf()

# 6. Encode categorical variables (Converts month names into numbers)
df_encoded = pd.get_dummies(df, columns=['month'], drop_first=True)

# 8. Split dataset into features (X) and target (y)
X = df_encoded.drop(columns=['sales'])
y = df_encoded['sales']

# 9. Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 10. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 11. Predict target values for test set
y_pred = model.predict(X_test)

# 12, 13 & 14. Calculate Performance Metrics (Your Report Card)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation Metrics ---")
print(f"Mean Absolute Error (MAE):     ${mae:.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"R² Score (Accuracy Grade):      {r2:.2f}")
# 15. Plot predicted vs actual values
sns.scatterplot(x=y_test, y=y_pred, alpha=0.8, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel('Actual Sales ($)')
plt.ylabel('Predicted Sales ($)')
plt.title('Actual vs Predicted Monthly Sales')
plt.tight_layout()
#plt.savefig('sales_predicted_vs_actual.png')
plt.show() # Pops it on your screen
plt.clf()