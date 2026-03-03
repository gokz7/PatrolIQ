# Step 4: Geographic Crime Hotspot Clustering - Hierarchical Clustering (10K Safe Version)

import pandas as pd                                   # I am importing pandas to load the dataset
import numpy as np                                    # I am importing numpy for numerical operations
import matplotlib.pyplot as plt                       # I am importing matplotlib to plot dendrogram
from sklearn.cluster import AgglomerativeClustering   # I am importing hierarchical clustering model
from sklearn.metrics import silhouette_score          # I am importing silhouette score to evaluate clustering
from sklearn.metrics import davies_bouldin_score      # I am importing Davies Bouldin index for evaluation
from scipy.cluster.hierarchy import dendrogram        # I am importing dendrogram function
from scipy.cluster.hierarchy import linkage           # I am importing linkage function to build tree

# ----------------------------------------------------
# Load Scaled Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_scaled.csv"     # I am loading dataset which already has scaled coordinates

df = pd.read_csv(file_path)                               # I am reading dataset into dataframe

print("Original Dataset Shape:", df.shape)                # I am printing dataset shape to confirm loading

# ----------------------------------------------------
# Reduce Sample Size to 10,000 (Memory Safe)
# ----------------------------------------------------

sample_size = 10000                                       # I am limiting dataset to 10k because hierarchical needs large memory

if len(df) > sample_size:                                 # I am checking if dataset is larger than 10k
    df_sample = df.sample(n=sample_size, random_state=42) # I am randomly sampling 10k rows for stable results
else:
    df_sample = df.copy()                                 # I am copying full dataset if already smaller

print("Dataset size used for Hierarchical:", len(df_sample))  # I am printing actual size used

# ----------------------------------------------------
# Select Scaled Geographic Features
# ----------------------------------------------------

X = df_sample[["Latitude_Scaled", "Longitude_Scaled"]]    # I am selecting only standardized latitude and longitude

# ----------------------------------------------------
# Apply Hierarchical Clustering
# ----------------------------------------------------

n_clusters = 6                                            # I am choosing 6 clusters to match KMeans comparison

hier_model = AgglomerativeClustering(                     # I am creating hierarchical clustering model
    n_clusters=n_clusters,                                # I am setting number of clusters
    linkage="ward"                                        # I am using Ward method for compact clusters
)

cluster_labels = hier_model.fit_predict(X)                # I am fitting model and getting cluster labels

df_sample["Geo_Cluster_Hierarchical"] = cluster_labels    # I am storing cluster labels inside dataframe

# ----------------------------------------------------
# Evaluate Clustering Performance
# ----------------------------------------------------

sil_score = silhouette_score(X, cluster_labels)           # I am calculating silhouette score

db_index = davies_bouldin_score(X, cluster_labels)        # I am calculating Davies Bouldin index

print("Silhouette Score:", round(sil_score, 4))           # I am printing silhouette score

print("Davies Bouldin Index:", round(db_index, 4))        # I am printing DB index

# ----------------------------------------------------
# Create Dendrogram (Using Same 10k Sample)
# ----------------------------------------------------

linked = linkage(X, method="ward")                        # I am computing hierarchical linkage matrix

plt.figure(figsize=(10, 6))                               # I am creating figure for dendrogram

dendrogram(                                               # I am plotting dendrogram
    linked,
    truncate_mode="level",                                # I am truncating tree levels for clarity
    p=5                                                   # I am limiting depth to 5 levels to avoid clutter
)

plt.title("Hierarchical Clustering Dendrogram (Truncated)")  # I am adding title

plt.xlabel("Sample Index")                                # I am labeling x axis

plt.ylabel("Distance")                                    # I am labeling y axis

plt.tight_layout()                                        # I am adjusting layout for proper spacing

plt.show()                                                # I am displaying dendrogram

print("Hierarchical clustering completed successfully.")  # I am confirming completion