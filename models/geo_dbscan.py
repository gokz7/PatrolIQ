# Step 4: Geographic Crime Hotspot Clustering - DBSCAN Full Tuning (50k Sample)

import pandas as pd   # I am importing pandas to load and manage my dataset
import numpy as np   # I am importing numpy for numerical operations
from sklearn.cluster import DBSCAN   # I am importing DBSCAN algorithm for density based clustering
from sklearn.metrics import silhouette_score   # I am importing silhouette score to evaluate cluster quality
from sklearn.metrics import davies_bouldin_score   # I am importing Davies Bouldin index to measure cluster separation

# ----------------------------------------------------
# Load Scaled Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_scaled.csv"   # I am loading dataset where geographic coordinates are already scaled
df = pd.read_csv(file_path)   # I am reading the dataset into dataframe

# ----------------------------------------------------
# Memory Safe Sampling (Using 50k as Requested)
# ----------------------------------------------------

sample_size = 50000   # I am using 50,000 records for DBSCAN clustering as required

if len(df) > sample_size:   # I am checking whether dataset is larger than 50k
    df = df.sample(n=sample_size, random_state=42)   # I am randomly sampling 50k records to control memory usage

print("Dataset size used for DBSCAN:", len(df))   # I am printing how many records are used

# ----------------------------------------------------
# Select Scaled Geographic Features
# ----------------------------------------------------

geo_data = df[["Latitude_Scaled", "Longitude_Scaled"]]   # I am selecting only standardized latitude and longitude

geo_scaled = geo_data.values   # I am converting selected columns into numpy array for model input

# ----------------------------------------------------
# DBSCAN Parameter Range (For Scaled Data)
# ----------------------------------------------------

eps_values = [0.18, 0.20, 0.22, 0.24, 0.26, 0.28]   # I am testing moderate small eps values to aim for 5 to 6 geographic hotspots
min_samples_value = 5   # I am setting minimum number of points to define dense region

results = []   # I am creating empty list to store tuning results

print("\nStarting DBSCAN tuning process...\n")   # I am indicating tuning has started

# ----------------------------------------------------
# Run DBSCAN For Each eps
# ----------------------------------------------------

for eps in eps_values:   # I am looping through each eps value to evaluate clustering behavior
    
    model = DBSCAN(eps=eps, min_samples=min_samples_value, n_jobs=-1)   # I am creating DBSCAN model and allowing parallel computation
    
    cluster_labels = model.fit_predict(geo_scaled)   # I am fitting the model and generating cluster labels
    
    total_points = len(cluster_labels)   # I am counting total records
    
    noise_points = sum(cluster_labels == -1)   # I am counting points labeled as noise
    
    noise_percentage = round((noise_points / total_points) * 100, 2)   # I am calculating noise percentage
    
    cluster_count = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)   # I am counting real clusters excluding noise
    
    if cluster_count > 1:   # I am ensuring at least two clusters exist before computing metrics
        
        mask = cluster_labels != -1   # I am removing noise points
        
        filtered_data = geo_scaled[mask]   # I am selecting only clustered data
        
        filtered_labels = cluster_labels[mask]   # I am selecting corresponding cluster labels
        
        silhouette = round(silhouette_score(filtered_data, filtered_labels), 4)   # I am calculating silhouette score
        
        db_index = round(davies_bouldin_score(filtered_data, filtered_labels), 4)   # I am calculating Davies Bouldin index
        
    else:
        silhouette = None   # Silhouette cannot be calculated if only one cluster
        db_index = None   # DB index cannot be calculated if only one cluster
    
    results.append([eps, cluster_count, noise_percentage, silhouette, db_index])   # I am storing results for this eps
    
    print("eps:", eps,
          "| Clusters:", cluster_count,
          "| Noise %:", noise_percentage,
          "| Silhouette:", silhouette,
          "| DB Index:", db_index)   # I am printing evaluation results for current eps

# ----------------------------------------------------
# Final Comparison Table
# ----------------------------------------------------

results_df = pd.DataFrame(results, columns=["eps", "Clusters", "Noise_%", "Silhouette", "Davies_Bouldin"])   # I am converting results into dataframe

print("\nFinal DBSCAN Tuning Summary:\n")   # I am printing summary header

print(results_df)   # I am displaying full comparison table

print("\nDBSCAN tuning completed successfully.")   # I am confirming completion