import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

marks = np.array([
    [40, 45],
    [42, 43],
    [50, 55],
    [52, 53],
    [60, 65],
    [62, 63],
    [80, 85],
    [78, 82],
    [90, 88],
    [85, 87]
])

kmeans = KMeans(n_clusters=3, random_state=0)

kmeans.fit(marks)

labels = kmeans.labels_

print("Student Cluster Groups:")
print(labels)

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

plt.scatter(marks[:,0], marks[:,1], c=labels, cmap='viridis', s=100)

centers = kmeans.cluster_centers_
plt.scatter(centers[:,0], centers[:,1], c='red', s=200, marker='X')

plt.title("Student Marks Clustering using K-Means")
plt.xlabel("Math Marks")
plt.ylabel("Science Marks")

plt.show()
