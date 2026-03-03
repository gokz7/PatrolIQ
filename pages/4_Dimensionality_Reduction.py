# Step 8: Dimensionality Reduction (PCA + t-SNE Interactive)

import streamlit as st                          # I am importing streamlit to build the app
import pandas as pd                             # I am importing pandas to handle dataset
import plotly.express as px                     # I am importing plotly for interactive plots
from sklearn.preprocessing import StandardScaler # I am importing scaler to normalize data
from sklearn.decomposition import PCA           # I am importing PCA for dimensionality reduction
from sklearn.manifold import TSNE               # I am importing t-SNE for nonlinear embedding

st.title("Dimensionality Reduction Analysis")   # I am setting page title

# -------------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------------

file_path = "data/processed/chicago_crime_scaled.csv"  # I am loading processed dataset
df = pd.read_csv(file_path)                            # I am reading dataset

st.write("Original Dataset Shape:", df.shape)          # I am displaying original shape

# -------------------------------------------------------
# 2. Select Numeric Columns and Clean
# -------------------------------------------------------

numeric_df = df.select_dtypes(include=["float64", "int64"])  # I am selecting numeric features only

numeric_df = numeric_df.dropna()                             # I am removing NaN rows

st.write("Dataset shape after removing NaN:", numeric_df.shape)  # I am showing cleaned size

# -------------------------------------------------------
# 3. Standardize Data (Required for PCA and t-SNE)
# -------------------------------------------------------

scaler = StandardScaler()                     # I am creating scaler object

scaled_data = scaler.fit_transform(numeric_df)  # I am normalizing all features

# =======================================================
# PCA SECTION
# =======================================================

st.subheader("Interactive PCA - 2D Projection")  # I am adding PCA section header

pca = PCA(n_components=2)                 # I am reducing to 2 principal components

pca_result = pca.fit_transform(scaled_data)  # I am applying PCA

df_pca = pd.DataFrame(                    # I am converting PCA output to dataframe
    pca_result,
    columns=["PC1", "PC2"]
)

fig_pca = px.scatter(                     # I am creating interactive scatter plot
    df_pca,
    x="PC1",
    y="PC2",
    opacity=0.6,
    title="PCA Projection"
)

fig_pca.update_layout(template="plotly_dark", height=600)  # I am styling plot

st.plotly_chart(fig_pca, use_container_width=True)  # I am displaying PCA plot

st.write("Explained Variance Ratio:", pca.explained_variance_ratio_)  # I am showing variance

# =======================================================
# t-SNE SECTION
# =======================================================

st.subheader("Interactive t-SNE - 2D Projection")  # I am adding t-SNE section header

# -------- IMPORTANT: Sampling for Performance --------

sample_size = 5000                                 # I am limiting to 5000 rows for performance

if len(scaled_data) > sample_size:                 # I am checking if dataset is large
    sample_indices = numeric_df.sample(n=sample_size, random_state=42).index  # I am sampling indices
    tsne_data = scaled_data[numeric_df.index.get_indexer(sample_indices)]     # I am selecting sampled rows
else:
    tsne_data = scaled_data                         # I am using full dataset if small

# -------------------------------------------------------

tsne = TSNE(                                       # I am creating t-SNE model
    n_components=2,
    perplexity=30,
    random_state=42,
    
)

tsne_result = tsne.fit_transform(tsne_data)        # I am applying t-SNE

df_tsne = pd.DataFrame(                            # I am converting output to dataframe
    tsne_result,
    columns=["Dim 1", "Dim 2"]
)

fig_tsne = px.scatter(                             # I am creating interactive t-SNE plot
    df_tsne,
    x="Dim 1",
    y="Dim 2",
    opacity=0.6,
    title="t-SNE Projection"
)

fig_tsne.update_layout(template="plotly_dark", height=600)  # I am styling t-SNE plot

st.plotly_chart(fig_tsne, use_container_width=True)  # I am displaying t-SNE plot