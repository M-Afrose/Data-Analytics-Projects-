import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
from scipy.stats import ttest_ind, chi2_contingency 
from sklearn.linear_model import LinearRegression

#Exploratory Data Analysis (EDA)                           "EDA helps me understand data quality, spot patterns, identify outliers, and check assumptions before building any model."
# Load data 
df = pd.read_csv("customer_data_10.csv")
print("\n" + "="*40)
print("Data")
print("="*40)
print(df)
# Summary statistics 
print("\n" + "="*40)
print("Summary statistics")
print("="*40)
print(df.describe()) 

# Gender distribution 
sns.countplot(x='Gender', data=df) 
plt.show() 

# Purchase distribution 
sns.histplot(df['Purchase_Amount'], bins=10, kde=True) 
plt.show() 

# Correlation 
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm') 
plt.show() 

# Hypothesis Testing Examples 
#A. T-Test – Compare purchases by marketing exposure
exposed = df[df['Marketing_Exposure']==1]['Purchase_Amount'] 
not_exposed = df[df['Marketing_Exposure']==0]['Purchase_Amount'] 
t_stat, p_value = ttest_ind(exposed, not_exposed) 
print("\n" + "="*40)
print("Values")
print("="*40)
print("T-test: t =", t_stat, "p =", p_value)

#B. Chi-Square Test – Gender vs Product Category
contingency = pd.crosstab(df['Gender'], df['Product_Category'])
print("\n" + "="*40)
print("Contingency")
print("="*40)
print(contingency)
chi2, p, dof, expected = chi2_contingency(contingency) 
print("\n" + "="*40)
print("chi2_contingency(contingency) ")
print("="*40)
print("Chi2:", chi2, "P-value:", p)

"The p-value is 0.37, which is greater than 0.05 — so there is no statistically significant relationship between gender and product category in this data."

# Regression Analysis Example 
X = df[['Age','Income','Marketing_Exposure']] 
y = df['Purchase_Amount']
print("\n" + "="*40)
print("X&Y Values")
print("="*40)
print("X Values")
print(X)
print("Y values(Purchase)")
print(y)
model = LinearRegression() 
model.fit(X, y) 
y_pred = model.predict(X) 
print("\n" + "="*40)
print("Intercept & Coefficients")
print("="*40)
print("Intercept:", model.intercept_) 
print("Coefficients:", model.coef_) 

# 3.Evaluate effect of marketing campaigns on purchase amount. 
print("\n" + "="*40)
print("Marketing Campaign Evaluation")
print("="*40)

# Marketing effect
effect = model.coef_[2]
print(f"Marketing adds: ${effect:.2f}")

if p_value < 0.05:
    print(" Marketing works")
else:
    print(" Marketing not working")
