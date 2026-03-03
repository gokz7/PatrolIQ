# Step 7: Unified MLflow Model Comparison (KMeans vs DBSCAN vs Hierarchical)

import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ---------------------------------------------------
# 1. MLflow Setup
# ---------------------------------------------------

os.environ.pop("MLFLOW_TRACKING_URI", None)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("PatrolIQ_Clustering_Experiments")

# ---------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------

file_path = "data/processed/chicago_crime_scaled.csv"
df = pd.read_csv(file_path)

df_50k = df.sample(n=50000, random_state=42)
X_50k = df_50k[["Latitude_Scaled", "Longitude_Scaled"]]

dataset_size_50k = len(df_50k)

# ===================================================
# DBSCAN
# ===================================================

with mlflow.start_run(run_name="DBSCAN_Geo_Clustering"):

    dbscan = DBSCAN(eps=0.20, min_samples=10)
    labels = dbscan.fit_predict(X_50k)

    n_clusters = len(set(labels) - {-1})
    noise_points = list(labels).count(-1)

    mask = labels != -1
    X_filtered = X_50k[mask]
    labels_filtered = labels[mask]

    if len(set(labels_filtered)) > 1:
        silhouette = silhouette_score(X_filtered, labels_filtered)
        db_index = davies_bouldin_score(X_filtered, labels_filtered)
    else:
        silhouette = -1
        db_index = -1

    mlflow.log_param("algorithm", "DBSCAN")
    mlflow.log_param("dataset_size", dataset_size_50k)

    mlflow.log_metric("n_clusters", n_clusters)
    mlflow.log_metric("noise_points", noise_points)
    mlflow.log_metric("silhouette_score", silhouette)
    mlflow.log_metric("davies_bouldin_index", db_index)

    mlflow.sklearn.log_model(dbscan, name="dbscan_model")

# ===================================================
# KMEANS
# ===================================================

with mlflow.start_run(run_name="KMeans_Geo_Clustering_K6"):

    kmeans = KMeans(n_clusters=6, random_state=42)
    labels = kmeans.fit_predict(X_50k)

    silhouette = silhouette_score(X_50k, labels)
    db_index = davies_bouldin_score(X_50k, labels)

    mlflow.log_param("algorithm", "KMeans")
    mlflow.log_param("k", 6)
    mlflow.log_param("dataset_size", dataset_size_50k)

    mlflow.log_metric("n_clusters", 6)
    mlflow.log_metric("silhouette_score", silhouette)
    mlflow.log_metric("davies_bouldin_index", db_index)

    mlflow.sklearn.log_model(kmeans, name="kmeans_model")

# ===================================================
# HIERARCHICAL (10k for memory safety)
# ===================================================

df_10k = df.sample(n=10000, random_state=42)
X_10k = df_10k[["Latitude_Scaled", "Longitude_Scaled"]]

with mlflow.start_run(run_name="Hierarchical_Geo_Clustering"):

    hier = AgglomerativeClustering(n_clusters=6, linkage="ward")
    labels = hier.fit_predict(X_10k)

    silhouette = silhouette_score(X_10k, labels)
    db_index = davies_bouldin_score(X_10k, labels)

    mlflow.log_param("algorithm", "Hierarchical")
    mlflow.log_param("n_clusters", 6)
    mlflow.log_param("dataset_size", 10000)

    mlflow.log_metric("n_clusters", 6)
    mlflow.log_metric("silhouette_score", silhouette)
    mlflow.log_metric("davies_bouldin_index", db_index)

    # Note: AgglomerativeClustering has no predict method
    mlflow.sklearn.log_model(hier, name="hierarchical_model")

print("All three models logged successfully.")