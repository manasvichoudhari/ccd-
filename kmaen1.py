# K-Means Clustering + Visualization

# Step 1: Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 2: Create sample dataset (Mall-like data)
# Columns: Annual Income & Spending Score
X = np.array([
    [15, 39], [16, 81], [17, 6], [18, 77], [19, 40],
    [20, 76], [21, 6], [22, 94], [23, 3], [24, 72],
    [25, 14], [26, 82], [27, 10], [28, 80], [29, 15],
    [30, 75], [31, 6], [32, 71], [33, 92], [34, 14]
])

# Step 3: Apply KMeans
kmeans = KMeans(n_clusters=3)
kmeans.fit(X)

# Step 4: Get labels & centroids
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# Step 5: Plot clusters
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X')
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("K-Means Clustering")
plt.show()