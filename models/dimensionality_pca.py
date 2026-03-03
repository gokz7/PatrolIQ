# Step 5: Dimensionality Reduction - PCA (Clean Professional Version)

import pandas as pd                              # I am loading dataset
import numpy as np                               # I am handling numerical operations
import matplotlib.pyplot as plt                  # I am plotting visualizations
from sklearn.preprocessing import StandardScaler # I am scaling features
from sklearn.decomposition import PCA            # I am applying PCA
from sklearn.impute import SimpleImputer         # I am handling missing values

# ----------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------

file_path = "data/processed/chicago_crime_encoded.csv"
df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# ----------------------------------------------------
# 2. Remove Redundant / Non-Analytical Columns
# ----------------------------------------------------

columns_to_drop = [
    "Latitude_Scaled",
    "Longitude_Scaled",
    "Geo_Cluster"      # remove cluster label if present
]

df = df.drop(columns=columns_to_drop, errors="ignore")

# ----------------------------------------------------
# 3. Select Numeric Features Only
# ----------------------------------------------------

numeric_df = df.select_dtypes(include=["int64", "float64"])

print("Total numeric features used for PCA:", numeric_df.shape[1])

# ----------------------------------------------------
# 4. Handle Missing Values
# ----------------------------------------------------

imputer = SimpleImputer(strategy="mean")
numeric_imputed = imputer.fit_transform(numeric_df)

# ----------------------------------------------------
# 5. Standard Scaling
# ----------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_imputed)

# ----------------------------------------------------
# 6. Apply PCA (Full Fit)
# ----------------------------------------------------

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

# ----------------------------------------------------
# 7. Determine Components for 70% Variance
# ----------------------------------------------------

components_70 = np.argmax(cumulative_variance >= 0.70) + 1

print("\nNumber of components to explain 70% variance:", components_70)
print("Cumulative variance at that point:", round(cumulative_variance[components_70 - 1], 4))

# ----------------------------------------------------
# 8. Identify Top 5 Important Features (PC1)
# ----------------------------------------------------

loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f"PC{i+1}" for i in range(len(pca.components_))],
    index=numeric_df.columns
)

feature_importance = loadings["PC1"].abs().sort_values(ascending=False)

top_5_features = feature_importance.head(5)

print("\nTop 5 Features Contributing Most to PC1:\n")
print(top_5_features)

# ----------------------------------------------------
# 9. Plot Cumulative Variance
# ----------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(cumulative_variance, marker="o")
plt.axhline(y=0.70, color="red", linestyle="--")
plt.title("Cumulative Explained Variance by PCA Components")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance")
plt.tight_layout()
plt.show()

# ----------------------------------------------------
# 10. 2D PCA Projection (Using Same PCA Model)
# ----------------------------------------------------

X_pca_2 = X_pca[:, :2]

plt.figure(figsize=(8, 6))
plt.scatter(X_pca_2[:, 0], X_pca_2[:, 1], s=2)
plt.title("2D PCA Projection of Crime Data")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.tight_layout()
plt.show()

print("\nPCA dimensionality reduction completed successfully.")

# Interpretation Guidance:
# PC1 captures the direction of maximum variance in the crime dataset.
# Features with highest absolute loadings contribute most to overall structural variation.
# If geographic variables dominate PC1, it indicates spatial structure explains most variance.