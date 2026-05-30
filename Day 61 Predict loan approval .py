import os #File Path Manager
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder #Text and Number Harmonizers
from sklearn.ensemble import RandomForestClassifier #Supervised Decision Tree Ensemble #Loan Approved (1) or Rejected (0).
from sklearn.cluster import KMeans #Unsupervised Pattern Grouper
from sklearn.metrics import accuracy_score, classification_report, silhouette_score  #exact percentage of correct loan predictions #gauges how tightly packed and distinct your unsupervised customer clusters are

# Set visualization style
sns.set_theme(style="whitegrid")

# ==========================================
# TASK 2 & 3: Load/Create Dataset & Explore
# ==========================================
print("Creating  Loan Dataset")
np.random.seed(42)
n_samples = 300

data = {
    'Customer_ID': [f"CUST_{i}" for i in range(1000, 1000 + n_samples)],
    'Age': np.random.randint(22, 65, n_samples),
    'Income_K': np.random.randint(30, 200, n_samples),      # Income in Thousands ($)
    'Credit_Score': np.random.randint(500, 850, n_samples), # Credit rating scale
    'Debt_Ratio': np.random.uniform(0.1, 0.6, n_samples),   # Debt-to-income ratio
    'Education': np.random.choice(['Graduate', 'Undergrad'], n_samples),
    'Married': np.random.choice(['Yes', 'No'], n_samples)
}
df = pd.DataFrame(data)
print("\n" + "="*50)
print("Loan Dataset ")
print("="*50)
print(data)

# Generate Target: Loan Approved (1) if Credit Score is decent and Debt Ratio isn't too high
df['Loan_Status'] = ((df['Credit_Score'] > 620) & (df['Debt_Ratio'] < 0.45)).astype(int)
print("\n Dataset Head Overview:")
print("\n" + "="*50)
print(df.head())
print("="*50)

print("="*50)
print("\n Dataset Structural Info:")
print("\n" + "="*50)
print(df.info())

# ==========================================
# TASK 4: Check for missing values
# ==========================================
print("\n Missing Values Count:")
print(df.isnull().sum())

# ==========================================
# TASK 6: Encode categorical variables
# ==========================================
# Encoding binary text values ('Yes'/'No', 'Graduate'/'Undergrad') into 1s and 0s
le = LabelEncoder()
df['Education'] = le.fit_transform(df['Education'])
print("="*50)
print("Education ")
print("\n" + "="*50)
print(df['Education'])

df['Married'] = le.fit_transform(df['Married'])
print("="*50)
print("Married ")
print("\n" + "="*50)
print(df['Married'])

print("\n Categorical columns encoded successfully.")

# ==========================================
# TASK 5 & 8: Split data into features and target (Supervised Setup)
# ==========================================
# Dropping descriptive IDs and our predictive classification target
X_class = df.drop(columns=['Customer_ID', 'Loan_Status'])
y_class = df['Loan_Status']
print(X_class)
print(y_class)

X_train, X_test, y_train, y_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)
print(X_train, X_test, y_train, y_test)

# ==========================================
# TASK 7: Scale numerical features
# ==========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# TASK 9 & 11: Train Classification Model & Predict
# ==========================================
classifier = RandomForestClassifier(random_state=42, n_estimators=100)
classifier.fit(X_train_scaled, y_train)
y_pred = classifier.predict(X_test_scaled)

# ==========================================
# TASK 12: Evaluate classification model
# ==========================================
accuracy = accuracy_score(y_test, y_pred)
print("\n [TASK 12] Supervised Model Evaluation:")
print(f"Loan Approval Accuracy Score: {accuracy * 100:.2f}%")
print("\nClassification Matrix Report:\n", classification_report(y_test, y_pred))

#==========================================
# TASK 13 & 14: Unsupervised Clustering & Elbow Method
# ==========================================
print("\n Running Unsupervised Segmentation on Income Profiles...")
# Selecting specific columns for income-tier customer segments
X_cluster = df[['Income_K', 'Credit_Score']]
X_cluster_scaled = scaler.fit_transform(X_cluster)

wcss = []  # Within-Cluster Sum of Squares
cluster_range = range(1, 11)

for k in cluster_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cluster_scaled)
    wcss.append(km.inertia_)

# Plotting the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(cluster_range, wcss, marker='o', linestyle='--', color='b')
plt.title('TASK 14: Elbow Method for Optimal Clusters')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# Based on the elbow inflection point, we choose optimal clusters = 3 (Low, Mid, High Wealth Tiers)
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Income_Cluster'] = kmeans_final.fit_transform(X_cluster_scaled).argmax(axis=1) # assigning cluster IDs    

# ==========================================
# TASK 15 & 17: Visualize Clusters & Check Silhouette Score
# ==========================================
sil_score = silhouette_score(X_cluster_scaled, kmeans_final.labels_)
print(f"\n✨ [TASK 17] Clustering Performance:")
print(f"Silhouette Score for {optimal_k} Customer Tiers: {sil_score:.4f}")

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df, x='Income_K', y='Credit_Score', 
    hue='Income_Cluster', palette='Set1', s=70, alpha=0.8, edgecolor='w'
)
plt.title(f'TASK 15: Customer Profiles Segmented by Income & Credit (K={optimal_k})')
plt.xlabel('Annual Income (in Thousands)')
plt.ylabel('Credit Score')
plt.legend(title='Customer Tier ID')
plt.show()
