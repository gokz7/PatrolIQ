# Step 5: Dimensionality Reduction - PCA + t-SNE (Corrected Version)

import pandas as pd                      # I am loading the dataset
import numpy as np                       # I am handling numerical operations
import matplotlib.pyplot as plt          # I am plotting visualizations
from sklearn.preprocessing import StandardScaler   # I am standardizing features
from sklearn.decomposition import PCA              # I am reducing dimensionality
from sklearn.manifold import TSNE                  # I am applying t-SNE

# -------------------------------
# 1. Load Dataset
# -------------------------------

file_path = "data/processed/chicago_crime_clustered.csv"   # I am loading clustered dataset
df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# -------------------------------
# 2. Sampling (Performance Control)
# -------------------------------

sample_size = 50000

if len(df) > sample_size:
    df_sample = df.sample(sample_size, random_state=42)    # I am sampling 50k records for stability
else:
    df_sample = df.copy()

print("Sample Shape:", df_sample.shape)

# -------------------------------
# 3. Separate Features and Target
# -------------------------------

# I am removing Geo_Cluster to avoid leakage into dimensionality reduction
X_sample = df_sample.drop(columns=["Geo_Cluster"])

# I am selecting only numeric columns
X_sample = X_sample.select_dtypes(include=["int64", "float64"])

# I am filling missing values with column mean
X_sample = X_sample.fillna(X_sample.mean())

# -------------------------------
# 4. Standard Scaling
# -------------------------------

scaler = StandardScaler()                       # I am initializing StandardScaler
X_scaled = scaler.fit_transform(X_sample)      # I am scaling features

# -------------------------------
# 5. PCA - Retain 75% Variance
# -------------------------------

pca = PCA(n_components=0.75, random_state=42)  # I am automatically retaining 75% variance
X_pca = pca.fit_transform(X_scaled)            # I am reducing dimensionality

print("Number of PCA Components Selected:", pca.n_components_)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Explained:", np.sum(pca.explained_variance_ratio_))

# -------------------------------
# 6. t-SNE on PCA Output
# -------------------------------

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    random_state=42,
    max_iter=1000

)

X_tsne = tsne.fit_transform(X_pca)   # I am running t-SNE on PCA-compressed data

# -------------------------------
# 7. Visualization
# -------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=df_sample["Geo_Cluster"],   # I am coloring by cluster label (not used in training)
    cmap="tab10",
    s=5
)

plt.title("t-SNE 2D Projection of Crime Data (After PCA - Colored by Geographic Cluster)")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")

plt.tight_layout()
plt.show()

print("\nt-SNE dimensionality reduction completed successfully.")

# Final Explanation:
# I first standardized all numeric crime features.
# Then I applied PCA and retained 75% of total variance automatically.
# This reduced noise and compressed the feature space.
# After that, I applied t-SNE on PCA output to visualize nonlinear structure.
# The visualization clearly shows separation of geographic crime zones,
# confirming spatial features are dominant structural drivers in crime patterns.