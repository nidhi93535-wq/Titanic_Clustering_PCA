import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# LOAD DATASET

df = pd.read_csv("dataset/clustered_titanic.csv")

print("Dataset Loaded Successfully!\n")

print("First 5 Rows:")
print(df.head())

# DATA PREPROCESSING

# Remove target column if present
if "Survived" in df.columns:
    X = df.drop(columns=["Survived"])
else:
    X = df.copy()

# Keep only numerical columns
X = X.select_dtypes(include=["int64", "float64", "bool"])

print("\nFeatures Used:")
print(X.columns)

# FEATURE SCALING

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed!")

# ELBOW METHOD

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig(
    "outputs/elbow_method.png"
)

plt.show()

# K-MEANS CLUSTERING

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("\nCluster Counts:")
print(df["Cluster"].value_counts())

# SAVE CLUSTERED DATASET

df.to_csv(
    "outputs/clustered_titanic.csv",
    index=False
)

print("\nClustered dataset saved!")

# PCA

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA Completed!")

print(
    "\nExplained Variance Ratio:"
)

print(
    pca.explained_variance_ratio_
)

# PCA CLUSTERS GRAPH

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters
)

plt.title("PCA Clusters")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig(
    "outputs/pca_clusters.png"
)

plt.show()

print("\nTask 4 Completed Successfully!")