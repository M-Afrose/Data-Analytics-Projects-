
# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D #Used for creating 3D graphs

from sklearn.preprocessing import StandardScaler #Scaling #Converts data to same 
from sklearn.cluster import KMeans #Groups data into K clusters 
from sklearn.cluster import AgglomerativeClustering #Hierarchical Clustering
from scipy.cluster.hierarchy import dendrogram, linkage #Tree diagram of hierarchical clustering

#1. Segment customers by purchasing behavior 

df = pd.read_csv("customer_segmentation.csv")
print(df)

print(df.head())

print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

features = df[['Age', 'Annual Income', 'Spending Score']]
print(features)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()


kmeans = KMeans(n_clusters=5, random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_features)

centroids = kmeans.cluster_centers_

print("Cluster Centroids:")
print(centroids)

df['KMeans_Cluster'] = kmeans_labels
print(df.head())

plt.figure(figsize=(8,6))

plt.scatter(
    scaled_features[:,0],
    scaled_features[:,1],
    c=kmeans_labels
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

linked = linkage(scaled_features, method='ward')

plt.figure(figsize=(10,5))

dendrogram(linked)

plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()


hc = AgglomerativeClustering(n_clusters=5)
hc_labels = hc.fit_predict(scaled_features)
df['Hierarchical_Cluster'] = hc_labels
print(df.head())

comparison = df[['KMeans_Cluster', 'Hierarchical_Cluster']]
print(comparison.head(20))

cluster_stats = df.groupby('KMeans_Cluster').agg({
    'Age':['mean','count'],
    'Annual Income':'mean',
    'Spending Score':'mean'
})

print(cluster_stats)
fig = plt.figure(figsize=(10,7))

ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    df['Age'],
    df['Annual Income'],
    df['Spending Score'],
    c=df['KMeans_Cluster']
)

ax.set_xlabel("Age")
ax.set_ylabel("Income")
ax.set_zlabel("Spending Score")

plt.title("3D Customer Clusters")

plt.show()
print("""
Business Insights:

Cluster 0:
High income and high spending customers.
Target with premium products.

Cluster 1:
Low income and low spending customers.
Offer discounts and promotions.

Cluster 2:
Young customers with high spending habits.
Good target for trendy products.

Cluster 3:
Older customers with moderate spending.
Focus on loyalty programs.

Cluster 4:
Balanced customer segment.
Maintain regular engagement.
""")

# 2.Group movies based on user ratings for recommendations
movies = pd.read_csv("movie_ratings.csv")
print(movies.head())
print(movies.isnull().sum())
movies.fillna(movies.mean(numeric_only=True), inplace=True)
print(movies.fillna(movies.mean(numeric_only=True), inplace=True))

movie_features = movies[['Rating', 'Watch_Time']]
print(movie_features)

scaler = StandardScaler()
scaled_movies = scaler.fit_transform(movie_features)

wcss = []

for i in range(1,11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(scaled_movies)
    wcss.append(km.inertia_)

plt.plot(range(1,11), wcss, marker='o')

plt.title("Movie Clustering Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")

plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)

movies['Movie_Cluster'] = kmeans.fit_predict(scaled_movies)

plt.figure(figsize=(8,6))

plt.scatter(
    movies['Rating'],
    movies['Watch_Time'],
    c=movies['Movie_Cluster']
)

plt.xlabel("Rating")
plt.ylabel("Watch Time")

plt.title("Movie Clusters")

plt.show()

linked = linkage(scaled_movies, method='ward')

plt.figure(figsize=(10,5))

dendrogram(linked)

plt.title("Movie Dendrogram")

plt.show()

agg = AgglomerativeClustering(n_clusters=4)

movies['Hierarchical_Cluster'] = agg.fit_predict(scaled_movies)
print(movies)


plt.figure(figsize=(8,6))

movie_stats = movies.groupby('Movie_Cluster').agg({
    'Rating':['mean','count'],
    'Watch_Time':'mean'
})

print(movie_stats)


print("""
Movie Cluster Insights:

Cluster 0:
Highly rated movies with long watch time.
Recommend as top trending movies.

Cluster 1:
Low rated movies.
Avoid recommending frequently.

Cluster 2:
Short watch-time movies.
Good for quick entertainment.

Cluster 3:
Popular among active users.
Recommend to similar audiences.
""")

