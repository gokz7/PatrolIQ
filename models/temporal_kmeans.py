# Step 4: Temporal Pattern Clustering - KMeans (Optimized Version)

import pandas as pd   # I am importing pandas to load the dataset
import numpy as np   # I am importing numpy for numerical operations
import matplotlib.pyplot as plt   # I am importing matplotlib for visualization
from sklearn.cluster import KMeans   # I am importing KMeans algorithm
from sklearn.preprocessing import StandardScaler   # I am importing scaler for normalization
from sklearn.metrics import silhouette_score   # I am importing silhouette score for evaluation

# ----------------------------------------------------
# Load Feature Engineered Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_features.csv"   # I am loading dataset with temporal features
df = pd.read_csv(file_path)   # I am reading dataset into dataframe

# ----------------------------------------------------
# Ensure Proper Numeric Temporal Features
# ----------------------------------------------------

df["Date"] = pd.to_datetime(df["Date"])   # I am ensuring Date is datetime format

df["Hour"] = df["Date"].dt.hour   # I am extracting hour (0–23)

df["Day_of_Week"] = df["Date"].dt.weekday   # I am converting weekday to numeric (0=Mon, 6=Sun)

df["Month"] = df["Date"].dt.month   # I am extracting month number (1–12)

df["Is_Weekend"] = df["Day_of_Week"].isin([5, 6]).astype(int)   # I am converting weekend flag to 0 or 1

# ----------------------------------------------------
# Select Temporal Features
# ----------------------------------------------------

X = df[["Hour", "Day_of_Week", "Month", "Is_Weekend"]]   # I am selecting temporal features for clustering

# ----------------------------------------------------
# Scale Features
# ----------------------------------------------------

scaler = StandardScaler()   # I am creating scaler object

X_scaled = scaler.fit_transform(X)   # I am standardizing temporal features

# ----------------------------------------------------
# Test K Values (3 to 5)
# ----------------------------------------------------

silhouette_scores = []   # I am creating list to store silhouette scores

k_range = range(3, 6)   # I am testing K = 3, 4, 5

print("Testing K values for Temporal Clustering:\n")

for k in k_range:   # I am looping through each K value
    
    model = KMeans(n_clusters=k, random_state=42)   # I am creating KMeans model
    
    labels = model.fit_predict(X_scaled)   # I am fitting model and generating cluster labels
    
    # -------------------------------
    # Sample Based Silhouette (Fast)
    # -------------------------------
    
    sample_size = 50000   # I am limiting evaluation to 50k records for speed
    
    if len(X_scaled) > sample_size:
        sample_indices = np.random.choice(len(X_scaled), sample_size, replace=False)   # I am randomly selecting 50k samples
        X_sample = X_scaled[sample_indices]   # I am selecting sample features
        labels_sample = labels[sample_indices]   # I am selecting sample labels
    else:
        X_sample = X_scaled   # I am using full dataset if smaller
        labels_sample = labels
    
    score = silhouette_score(X_sample, labels_sample)   # I am calculating silhouette on sample
    
    silhouette_scores.append(score)   # I am storing silhouette score
    
    print("K =", k, "| Silhouette Score =", round(score, 4))

# ----------------------------------------------------
# Select Best K
# ----------------------------------------------------

best_k = k_range[np.argmax(silhouette_scores)]   # I am selecting K with highest silhouette score

print("\nBest K selected for temporal clustering:", best_k)

# ----------------------------------------------------
# Train Final Model
# ----------------------------------------------------

final_model = KMeans(n_clusters=best_k, random_state=42)   # I am creating final temporal model

df["Temporal_Cluster"] = final_model.fit_predict(X_scaled)   # I am assigning cluster labels

# ----------------------------------------------------
# Cluster Summary
# ----------------------------------------------------

cluster_summary = df.groupby("Temporal_Cluster")[["Hour", "Day_of_Week", "Month", "Is_Weekend"]].mean()

print("\nCluster Summary (Average Temporal Values):\n")

print(cluster_summary)   # I am printing average time behavior for each cluster

# ----------------------------------------------------
# Identify Peak Crime Hour
# ----------------------------------------------------

hour_counts = df["Hour"].value_counts().sort_index()   # I am counting number of crimes per hour

peak_hour = hour_counts.idxmax()   # I am identifying hour with highest crimes

print("\nPeak Crime Hour:", peak_hour)

# ----------------------------------------------------
# Visualize Hourly Distribution
# ----------------------------------------------------

plt.figure(figsize=(10, 5))   # I am creating figure

plt.bar(hour_counts.index, hour_counts.values)   # I am plotting hour vs crime count

plt.title("Crime Distribution by Hour")

plt.xlabel("Hour of Day")

plt.ylabel("Number of Crimes")

plt.tight_layout()

plt.show()   # I am displaying hourly chart

# ----------------------------------------------------
# Save Dataset
# ----------------------------------------------------

df.to_csv("data/processed/chicago_crime_temporal_clustered.csv", index=False)   # I am saving updated dataset

print("\nTemporal clustering completed successfully.")