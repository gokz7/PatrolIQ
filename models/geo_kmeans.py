# Step 4: Final Geographic Clustering Model - KMeans Deployment Version

import pandas as pd   # I am importing pandas to load dataset
import numpy as np   # I am importing numpy for numerical operations
from sklearn.cluster import KMeans   # I am importing KMeans clustering model
from sklearn.metrics import silhouette_score   # I am importing silhouette score
from sklearn.metrics import davies_bouldin_score   # I am importing DB index

# ----------------------------------------------------
# Load Encoded Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_encoded.csv"   # I am loading fully processed dataset
df = pd.read_csv(file_path)   # I am reading dataset into dataframe

# ----------------------------------------------------
# Select Geographic Features
# ----------------------------------------------------

X = df[["Latitude_Scaled", "Longitude_Scaled"]]   # I am selecting scaled coordinates for clustering

# ----------------------------------------------------
# Apply Final KMeans Model
# ----------------------------------------------------

optimal_k = 6   # I am selecting 6 clusters for deployment patrol zones

kmeans_final = KMeans(n_clusters=optimal_k, random_state=42)   # I am creating final KMeans model

df["Geo_Cluster"] = kmeans_final.fit_predict(X)   # I am fitting model and assigning cluster labels

# ----------------------------------------------------
# # Evaluation Metrics (Computed on 50k sample for speed)
# ----------------------------------------------------

df_sample = df.sample(n=50000, random_state=42)

X_sample = df_sample[["Latitude_Scaled", "Longitude_Scaled"]]
labels_sample = df_sample["Geo_Cluster"]

sil_score = silhouette_score(X_sample, labels_sample)
db_index = davies_bouldin_score(X_sample, labels_sample)

print("Final Deployment Model Metrics (50k Sample):")
print("Silhouette Score:", round(sil_score, 4))
print("Davies Bouldin Index:", round(db_index, 4))

# ----------------------------------------------------
# Save Final Clustered Dataset
# ----------------------------------------------------

df.to_csv("data/processed/chicago_crime_clustered.csv", index=False)   # I am saving dataset with final cluster labels

print("Final KMeans geographic clustering model deployed successfully.")

#DBSCAN has best mathematical clustering quality.

#But DBSCAN produces only 2 macro zones.

#Requirement needs 5 to 6 patrol zones.

#KMeans produces 6 interpretable zones.

#Hierarchical performs worst numerically.

#So the correct deployment decision is:

#KMeans (K = 6)

#Because operational segmentation requirement outweighs density optimality.

