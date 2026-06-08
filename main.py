import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Basic Analysis
print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())

# Age Distribution
plt.figure(figsize=(8,5))
plt.hist(df["Age"], bins=10)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.show()

# Select Features for Clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# K-Means Clustering
kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

df["Cluster"] = kmeans.fit_predict(X)

# Cluster Results
print("\nCluster Results:")
print(df.head(10))

# Customer Segmentation Graph
plt.figure(figsize=(10,7))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    s=100
)

plt.title("Customer Segmentation Analysis")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.grid(True)

plt.show()

# Cluster Centers
centers = kmeans.cluster_centers_

plt.figure(figsize=(10,7))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    s=100
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    s=300,
    marker="X"
)

plt.title("Customer Segments with Cluster Centers")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.grid(True)

plt.show()

# Cluster Statistics
print("\nCustomers in Each Cluster:")
print(df["Cluster"].value_counts())

print("\nAverage Values Per Cluster:")
print(
    df.groupby("Cluster")[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ].mean()
)

# Elbow Method
wcss = []

for i in range(1, 11):
    km = KMeans(
        n_clusters=i,
        random_state=42
    )

    km.fit(X)

    wcss.append(km.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()

# Save Output
df.to_csv(
    "customer_segments_output.csv",
    index=False
)

print("\nProject Completed Successfully!")
print("customer_segments_output.csv saved.")