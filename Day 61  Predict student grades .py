import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score  #exact percentage of correct loan predictions #gauges how tightly packed and distinct your unsupervised customer clusters are

# Set visualization style
sns.set_theme(style="whitegrid")

# ==========================================
# TASK 2 & 3: Load/Create Dataset & Explore
# ==========================================
print(" Creating  Student Dataset")
np.random.seed(42)
n_students = 300

# Generating 6 behavioral metrics for study habits
data = {
    'Student_ID': [f"STU_{i}" for i in range(5000, 5000 + n_students)],
    'Study_Hours_Week': np.random.uniform(2, 25, n_students),
    'Attendance_Rate': np.random.uniform(60, 100, n_students),
    'Screen_Time_Hours': np.random.uniform(1, 8, n_students),
    'Sleep_Hours': np.random.uniform(5, 9, size=n_students),
    'Assignments_Turned_In': np.random.randint(5, 15, n_students)
}
df_students = pd.DataFrame(data)
print("\n" + "="*50)
print("Student  Dataset ")
print("="*50)
print(df_students)

# Generate Continuous Target: Final Grade (0 to 100) based heavily on Study Hours and Attendance
base_grade = (df_students['Study_Hours_Week'] * 1.8) + (df_students['Attendance_Rate'] * 0.5) + np.random.normal(10, 3, n_students)
print("\n" + "="*50)
print("Base Grade ")
print("="*50)
print(base_grade)
df_students['Final_Grade'] = np.clip(base_grade, 0, 100) # Keep grades strictly between 0-100
print("\n" + "="*50)
print("Final Grade ")
print("="*50)
print(df_students['Final_Grade'])

# ==========================================
# TASK 5 & 8: Split data into features and target (Supervised Setup)
# ==========================================
# Dropping ID and our continuous regression target variable
X_reg = df_students.drop(columns=['Student_ID', 'Final_Grade'])
y_reg = df_students['Final_Grade']

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# ==========================================
# TASK 7: Scale numerical features
# ==========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# TASK 10 & 11: Train Regression Model & Predict
# ==========================================
regressor = LinearRegression()
regressor.fit(X_train_scaled, y_train)
y_pred = regressor.predict(X_test_scaled)

# ==========================================
# TASK 12: Evaluate Regression model
# ==========================================
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\n[TASK 12] Supervised Model Evaluation:")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} marks")
print(f"R² (Variance Explained Score): {r2:.4f} ({r2*100:.2f}%)")

# ==========================================
# TASK 16: Apply PCA for Dimensionality Reduction (Unsupervised Setup)
# ==========================================
print("\n Compressing Student Behavior Profiles using PCA")
# Scaling all 6 original student features for PCA tracking
X_all_scaled = scaler.fit_transform(X_reg)

# Reducing 6 columns down to 2 essential coordinate dimensions (PC1 and PC2)
pca = PCA(n_components=2)
X_pca_2d = pca.fit_transform(X_all_scaled)
var_explained = sum(pca.explained_variance_ratio_) * 100
print(f"Variance retained in 2D space: {var_explained:.2f}%")

# ==========================================
# TASK 13: Apply K-Means Clustering on Reduced PCA Space
# ==========================================
optimal_k = 3 # Grouping into 3 profiles: e.g., High-Effort, Low-Engagement, Distracted
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_students['Behavior_Cluster'] = kmeans.fit_predict(X_pca_2d)

# ==========================================
# TASK 17: Evaluate cluster compactness using silhouette score
# ==========================================
sil_score = silhouette_score(X_pca_2d, kmeans.labels_)
print(f"\n [TASK 17] Clustering Performance:")
print(f"Silhouette Score for {optimal_k} Student Groups: {sil_score:.4f}")

# ==========================================
# TASK 15: Visualize clusters using scatter plot
# ==========================================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x=X_pca_2d[:, 0], y=X_pca_2d[:, 1], 
    hue=df_students['Behavior_Cluster'], palette='viridis', s=70, alpha=0.8, edgecolor='w'
)
plt.title(f'TASK 15: Student Profiles Segmented via 2D PCA Components (K={optimal_k})')
plt.xlabel('PC 1 (Academic Engagement Index)')
plt.ylabel('PC 2 (Screen Time / Lifestyle Index)')
plt.legend(title='Student Cluster ID')
plt.show()

# ==========================================
# TASK 18: Compare Supervised vs Unsupervised Results
# ==========================================
print("\n [TASK 18] Cross-Comparing Clusters with Mean Predicted Grades:")
cluster_profile = df_students.groupby('Behavior_Cluster')['Final_Grade'].mean().reset_index()
print(cluster_profile)