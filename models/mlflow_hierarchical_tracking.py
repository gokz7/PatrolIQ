# Step: MLflow Tracking for Hierarchical Geographic Clustering (10K Sample)

import pandas as pd                                   # I am importing pandas to load dataset
import mlflow                                         # I am importing mlflow for experiment tracking
import mlflow.sklearn                                 # I am importing sklearn logging support
from sklearn.cluster import AgglomerativeClustering   # I am importing hierarchical clustering model
from sklearn.metrics import silhouette_score          # I am importing silhouette score
from sklearn.metrics import davies_bouldin_score      # I am importing DB index

# ----------------------------------------------------
# Load Scaled Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_scaled.csv"     # I am loading scaled dataset

df = pd.read_csv(file_path)                               # I am reading dataset

# ----------------------------------------------------
# Sample 10,000 Records (Memory Safe)
# ----------------------------------------------------

sample_size = 10000                                       # I am limiting to 10k

if len(df) > sample_size:                                 # I am checking dataset size
    df_sample = df.sample(n=sample_size, random_state=42) # I am sampling 10k rows
else:
    df_sample = df.copy()                                 # I am copying full dataset

# ----------------------------------------------------
# Select Features
# ----------------------------------------------------

X = df_sample[["Latitude_Scaled", "Longitude_Scaled"]]    # I am selecting scaled coordinates

# ----------------------------------------------------
# Start MLflow Experiment
# ----------------------------------------------------

mlflow.set_experiment("PatrolIQ_Clustering_Experiments")

with mlflow.start_run(run_name="Hierarchical_Geo_Clustering_10K"):

    n_clusters = 6                                        # I am setting cluster count

    model = AgglomerativeClustering(                      # I am creating hierarchical model
        n_clusters=n_clusters,
        linkage="ward"
    )

    cluster_labels = model.fit_predict(X)                 # I am fitting model

    sil_score = silhouette_score(X, cluster_labels)       # I am calculating silhouette score

    db_index = davies_bouldin_score(X, cluster_labels)    # I am calculating DB index

    # ---------------------------
    # Log Parameters
    # ---------------------------

    mlflow.log_param("algorithm", "Hierarchical")         # I am logging algorithm name

    mlflow.log_param("n_clusters", n_clusters)            # I am logging cluster count

    mlflow.log_param("dataset_size", len(df_sample))      # I am logging dataset size

    # ---------------------------
    # Log Metrics
    # ---------------------------

    mlflow.log_metric("silhouette_score", sil_score)      # I am logging silhouette score

    mlflow.log_metric("davies_bouldin_index", db_index)   # I am logging DB index

    # ---------------------------
    # Log Model
    # ---------------------------

    mlflow.sklearn.log_model(model, "hierarchical_model") # I am saving model artifact

    print("Hierarchical Model Logged Successfully")
    print("Silhouette:", round(sil_score, 4))
    print("DB Index:", round(db_index, 4))