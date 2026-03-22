# K-Means + Elbow + Evaluation (All in One)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Sample dataset
X = np.array([
    [15, 39], [16, 81], [17, 6], [18, 77], [19, 40],
    [20, 76], [21, 6], [22, 94], [23, 3], [24, 72],
    [25, 14], [26, 82], [27, 10], [28, 80], [29, 15],
    [30, 75], [31, 6], [32, 71], [33, 92], [34, 14]
])

# 🔹 Step 1: Elbow Method
inertia_values = []
k_range = range(1, 10)

for k in k_range:
    km = KMeans(n_clusters=k)
    km.fit(X)
    inertia_values.append(km.inertia_)

# Plot Elbow Graph
plt.plot(k_range, inertia_values, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# 🔹 Step 2: Choose Best K (example: 3)
kmeans = KMeans(n_clusters=3)
kmeans.fit(X)

labels = kmeans.labels_

# 🔹 Step 3: Evaluation
print("Inertia:", kmeans.inertia_)
print("Silhouette Score:", silhouette_score(X, labels))