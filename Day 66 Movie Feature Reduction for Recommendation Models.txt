import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans #Movie Grouper / Segments
from sklearn.metrics import silhouette_score #Cluster Quality Check #(Score -1 to +1) #projection='3d'-3D Axis Drawing (X, Y, Z)

# ==========================================================
# 1 & 2. Create Movie Dataset (Simulated MovieLens Data)
# ==========================================================
print(" Creating Movie Recommendation Dataset")
np.random.seed(42)


# Attributes for 100 movies (Budget, Runtime, Rating, Votes, Action, Comedy scores)
data = {
    'Budget_M': np.random.uniform(5, 200, 100),       # Budget in Millions
    'Runtime_Min': np.random.uniform(80, 180, 100),   # Movie length in minutes
    'Avg_Rating': np.random.uniform(1.0, 5.0, 100),   # User rating (1 to 5)
    'Total_Votes': np.random.randint(100, 50000, 100), # Total users voted
    'Action_Score': np.random.uniform(0, 10, 100),    # Action genre intensity
    'Comedy_Score': np.random.uniform(0, 10, 100)     # Comedy genre intensity
}
movie_df = pd.DataFrame(data)
print("\n" + "="*40)
print("Movie DataFrame")
print("="*40)
print(movie_df)

# ==========================================================
# 3 & 4. Select Numerical Features and Standardize (Scale)
# ==========================================================
X_raw = movie_df.copy() 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print("\n" + "="*40)
print("Numerical Features and Standardize (Scale)")
print("="*40)
print(X_scaled[:2])


# ==========================================================
# 5, 9 & 10. 2D vs 3D PCA & Variance Comparison
# ==========================================================
pca_2 = PCA(n_components=2).fit(X_scaled)
pca_3 = PCA(n_components=3)
X_pca_3d = pca_3.fit_transform(X_scaled)
print("\n" + "="*40)
print("2D vs 3D PCA & Variance Comparison")
print("="*40)
(X_pca_3d[:3])

var_2d = sum(pca_2.explained_variance_ratio_) * 100
var_3d = sum(pca_3.explained_variance_ratio_) * 100
print(f"\n  Variance Comparison:")
print(f"Variance explained by 2 Components: {var_2d:.2f}%")
print(f"Variance explained by 3 Components: {var_3d:.2f}%")

# ==========================================================
# 15 & 16. K-Means Clustering Comparison (Before vs After PCA)
# ==========================================================
# Before PCA: Clustering using all 6 original columns
kmeans_raw = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled)
score_before = silhouette_score(X_scaled, kmeans_raw.labels_)

# After PCA: Clustering using only the 3 reduced components
kmeans_pca = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_pca_3d)
score_after = silhouette_score(X_pca_3d, kmeans_pca.labels_)

print(f"\n [Task 16] Clustering Performance (Silhouette Score Check):")
print(f"Silhouette Score BEFORE PCA (6D Raw Data): {score_before:.4f}")
print(f"Silhouette Score AFTER PCA (3D Reduced Data): {score_after:.4f}  <-- (Higher score means cleaner clusters!)")

# ==========================================================
# 9. Visualize 3-Component PCA in a 3D Plot
# ==========================================================
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Color code data points based on their K-Means cluster assignments
scatter = ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2], 
                     c=kmeans_pca.labels_, cmap='viridis', s=50, alpha=0.8, edgecolors='w')

ax.set_title("TASK 9: 3D PCA Movie Segmentation Space")
ax.set_xlabel("PC 1 (Scale/Popularity)")
ax.set_ylabel("PC 2 (Genre Theme)")
ax.set_zlabel("PC 3 (Quality/Rating)")
fig.colorbar(scatter, ax=ax, label="Movie Cluster ID")
plt.show()
