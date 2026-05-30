import numpy as np
import pandas as pd 
from sklearn.preprocessing import StandardScaler 
from sklearn.decomposition import PCA 
import matplotlib.pyplot as plt

np.random.seed(42)
dummy_data = {
    'Age': np.random.randint(18, 70, 150),                   
    'Income': np.random.randint(20000, 150000, 150),         
    'Spending_Score': np.random.randint(1, 100, 150),         # Purchase habits score (1-100)
    'Savings': np.random.randint(5000, 80000, 150),          
    'Debt': np.random.randint(0, 40000, 150) }    

df_generated = pd.DataFrame(dummy_data)
df_generated.to_csv("customer_data.csv", index=False)
print(" 'customer_data.csv' successfully created inside your folder!")     
print("\n" + "="*40)
print("customer_data")
print("="*40  )
print(df_generated) 
 
df = pd.read_csv("customer_data.csv") 
X = df[['Age', 'Income', 'Spending_Score', 'Savings', 'Debt']] 

print("\n First 5 Rows of your Customer Data Matrix (X):")
print(X.head())

# Step 1: Standardize data 
scaler = StandardScaler() 
X = df[['Age', 'Income', 'Spending_Score', 'Savings', 'Debt']]
X_scaled = scaler.fit_transform(X)

# Step 2: Apply PCA 
pca = PCA(n_components=2) 
X_pca = pca.fit_transform(X_scaled)

# Step 3: Visualize results 
plt.scatter(X_pca[:, 0], X_pca[:, 1], c='blue') 
plt.xlabel('Principal Component 1') 
plt.ylabel('Principal Component 2') 
plt.title('PCA - Customer Data') 
plt.show() 
# Step 4: Explained Variance 
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

