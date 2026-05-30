
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# 1. Load CSV dataset
df = pd.read_csv('car_prices.csv')

# 2. Preview dataset with head()
print("--- Head ---")
print(df.head())

# 3. Check data types with dtypes
print("\n--- Data Types ---")
print(df.dtypes)

#4 & 5. Handle missing values (there are none, but let's implement the steps safely)
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
    print(df[col])

#cat_cols = df.select_dtypes(include=['object', 'category']).columns
cat_cols = df.select_dtypes(include=['object', 'category', 'str']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    print(df[col])


df = pd.read_csv('car_prices.csv')
num_cols = ['year', 'mileage', 'price']
print(num_cols)

plt.clf()
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix (Numerical Features)')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
plt.show()
plt.clf()

# 17. Visualize feature vs target scatter plots
for col in ['mileage', 'year']:
    sns.scatterplot(data=df, x=col, y='price')
    plt.title(f'{col.capitalize()} vs Price')
    plt.tight_layout()
    plt.savefig(f'{col}_vs_price.png')
    plt.clf()

# 6. Encode categorical variables
df_encoded = pd.get_dummies(df, columns=['brand'], drop_first=True)
print(df_encoded)

# 8. Split dataset into features (X) and target (y)
X = df_encoded.drop(columns=['price'])
y = df_encoded['price']

# 9. Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 10. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 11. Predict target values for test set
y_pred = model.predict(X_test)

# 12, 13 & 14. Calculate Evaluation Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Evaluation Metrics ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")

# 15. Plot predicted vs actual values
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted Car Prices')
plt.tight_layout()
#plt.savefig('predicted_vs_actual.png')
plt.show()
plt.clf()