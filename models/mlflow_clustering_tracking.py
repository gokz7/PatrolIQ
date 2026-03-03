import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ---------------------------------------
# 1. FORCE CLEAN MLflow CONFIGURATION
# ---------------------------------------
os.environ.pop("MLFLOW_TRACKING_URI", None)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("PatrolIQ_Clustering_Experiments")

# ---------------------------------------
# 2. Load Dataset
# ---------------------------------------
file_path = "data/processed/chicago_crime_scaled.csv"
df = pd.read_csv(file_path)

df_sample = df.sample(n=50000, random_state=42)
X = df_sample[["Latitude_Scaled", "Longitude_Scaled"]]
dataset_size = len(df_sample)

# ---------------------------------------
# 3. DBSCAN Parameters
# ---------------------------------------
eps_value = 0.20
min_samples_value = 10

# ---------------------------------------
# 4. Start MLflow Run
# ---------------------------------------
with mlflow.start_run(run_name="DBSCAN_Geo_Clustering"):

    dbscan = DBSCAN(eps=eps_value, min_samples=min_samples_value)
    cluster_labels = dbscan.fit_predict(X)

    # Count clusters (excluding noise)
    unique_clusters = set(cluster_labels)
    n_clusters = len(unique_clusters - {-1})
    noise_points = list(cluster_labels).count(-1)

    # Remove noise for metric calculation
    mask = cluster_labels != -1
    X_filtered = X[mask]
    labels_filtered = cluster_labels[mask]

    if len(set(labels_filtered)) > 1:
        silhouette = silhouette_score(X_filtered, labels_filtered)
        db_index = davies_bouldin_score(X_filtered, labels_filtered)
    else:
        silhouette = -1
        db_index = -1

    # Log parameters
    mlflow.log_param("algorithm", "DBSCAN")
    mlflow.log_param("eps", eps_value)
    mlflow.log_param("min_samples", min_samples_value)
    mlflow.log_param("dataset_size", dataset_size)

    # Log metrics
    mlflow.log_metric("n_clusters", n_clusters)
    mlflow.log_metric("noise_points", noise_points)
    mlflow.log_metric("silhouette_score", silhouette)
    mlflow.log_metric("davies_bouldin_index", db_index)

    # Log model
    mlflow.sklearn.log_model(dbscan, name="dbscan_model")

    print("Clusters found:", n_clusters)
    print("Noise points:", noise_points)
    print("Silhouette Score:", silhouette)
    print("Davies-Bouldin Index:", db_index)

print("DBSCAN experiment successfully logged to MLflow.")
