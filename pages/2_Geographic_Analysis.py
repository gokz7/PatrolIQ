import streamlit as st   # I am importing streamlit for UI
import pandas as pd   # I am importing pandas to load dataset
import matplotlib.pyplot as plt   # I am importing matplotlib for visualization

st.title("Geographic Crime Clustering Analysis")   # I am setting the page title

@st.cache_data   # I am caching the dataset to improve performance
def load_data():
    df = pd.read_csv("data/processed/chicago_crime_clustered.csv")   # I am loading final clustered dataset
    return df

df = load_data()   # I am calling the cached function

st.write("Total Records:", len(df))   # I am displaying dataset size

view_option = st.radio(
    "Select View Type",
    ["All Clusters", "Single Cluster"]
)   # I am allowing user to switch between full view and filtered view

fig, ax = plt.subplots()   # I am creating figure for plotting

if view_option == "All Clusters":
    
    for cluster in sorted(df["Geo_Cluster"].unique()):
        cluster_df = df[df["Geo_Cluster"] == cluster]   # I am filtering cluster wise
        ax.scatter(
            cluster_df["Longitude"],
            cluster_df["Latitude"],
            s=1,
            label=f"Cluster {cluster}"
        )   # I am plotting each cluster separately

    ax.legend(markerscale=6)   # I am adding legend for cluster identification
    ax.set_title("Geographic Distribution - All Patrol Zones")   # I am setting title

else:
    
    cluster_options = sorted(df["Geo_Cluster"].unique())   # I am extracting cluster options
    
    selected_cluster = st.selectbox(
        "Select Patrol Zone Cluster",
        cluster_options
    )   # I am allowing interactive filtering
    
    filtered_df = df[df["Geo_Cluster"] == selected_cluster]   # I am filtering dataset
    
    ax.scatter(
        filtered_df["Longitude"],
        filtered_df["Latitude"],
        s=1
    )   # I am plotting selected cluster only
    
    ax.set_title(f"Geographic Distribution - Cluster {selected_cluster}")   # I am setting dynamic title

ax.set_xlabel("Longitude")   # I am labeling X axis
ax.set_ylabel("Latitude")   # I am labeling Y axis

st.pyplot(fig)   # I am rendering plot in streamlit