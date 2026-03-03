# Step 4: Geographic Risk Heatmap - Patrol Risk Zones

import pandas as pd   # I am importing pandas to load dataset
import matplotlib.pyplot as plt   # I am importing matplotlib for visualization

# ----------------------------------------------------
# Load Final Clustered Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_clustered.csv"   # I am loading dataset with Geo_Cluster labels
df = pd.read_csv(file_path)   # I am reading dataset into dataframe

# ----------------------------------------------------
# Calculate Crime Count per Cluster
# ----------------------------------------------------

cluster_counts = df["Geo_Cluster"].value_counts().sort_index()   # I am counting crimes per geographic cluster

print("Crime Count per Geographic Cluster:\n")
print(cluster_counts)

# ----------------------------------------------------
# Rank Clusters by Risk Level
# ----------------------------------------------------

cluster_rank = cluster_counts.rank(method="dense", ascending=False)   # I am ranking clusters from highest to lowest crime

# Create risk label mapping
risk_mapping = {}

for cluster_id in cluster_counts.index:
    
    rank_value = cluster_rank[cluster_id]
    
    if rank_value == 1:
        risk_mapping[cluster_id] = "High"
    elif rank_value <= 3:
        risk_mapping[cluster_id] = "Medium"
    else:
        risk_mapping[cluster_id] = "Low"

# Assign risk label to dataset
df["Risk_Level"] = df["Geo_Cluster"].map(risk_mapping)

print("\nCluster Risk Levels:\n")
print(pd.Series(risk_mapping))

# ----------------------------------------------------
# Define Color Mapping
# ----------------------------------------------------

color_map = {
    "High": "red",
    "Medium": "yellow",
    "Low": "green"
}

colors = df["Risk_Level"].map(color_map)

# ----------------------------------------------------
# Plot Risk Heatmap
# ----------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    df["Longitude"],
    df["Latitude"],
    c=colors,
    s=2
)

plt.title("Geographic Crime Risk Zones")

plt.xlabel("Longitude")

plt.ylabel("Latitude")

plt.tight_layout()

plt.show()

print("\nGeographic risk heatmap generated successfully.")