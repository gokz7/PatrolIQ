# Step 8: MLflow Model Comparison Dashboard

import streamlit as st                         # I am importing streamlit to build UI
import pandas as pd                            # I am importing pandas to handle data
import mlflow                                  # I am importing mlflow to read experiment data
from mlflow.tracking import MlflowClient       # I am importing client to query MLflow
import plotly.express as px                    # I am importing plotly for charts

st.title("Model Performance Monitoring")       # I am setting page title

# -------------------------------------------------------
# 1. Connect to MLflow Tracking Database
# -------------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # I am connecting to same SQLite backend

experiment_name = "PatrolIQ_Clustering_Experiments"  # I am defining experiment name

experiment = mlflow.get_experiment_by_name(experiment_name)  # I am retrieving experiment

if experiment is None:                          # I am checking if experiment exists
    st.error("Experiment not found.")
    st.stop()

# -------------------------------------------------------
# 2. Fetch All Runs
# -------------------------------------------------------

runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])  # I am retrieving runs

if runs.empty:                                  # I am checking if no runs found
    st.warning("No runs available.")
    st.stop()

# -------------------------------------------------------
# 3. Select Important Columns
# -------------------------------------------------------

columns_to_display = [
    "params.algorithm",
    "params.k",
    "params.eps",
    "params.min_samples",
    "metrics.silhouette_score",
    "metrics.davies_bouldin_index",
    "metrics.n_clusters"
]

available_columns = [col for col in columns_to_display if col in runs.columns]  # I am filtering existing columns

display_df = runs[available_columns]    # I am selecting important columns

display_df = display_df.sort_values(by="metrics.silhouette_score", ascending=False)  # I am sorting by silhouette

st.subheader("Model Comparison Table")

st.dataframe(display_df, use_container_width=True)  # I am displaying comparison table

# -------------------------------------------------------
# 4. Visual Comparison Chart
# -------------------------------------------------------

if "metrics.silhouette_score" in display_df.columns:

    fig = px.bar(
        display_df,
        x="params.algorithm",
        y="metrics.silhouette_score",
        title="Silhouette Score Comparison",
        color="params.algorithm",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------
# 5. Highlight Best Model
# -------------------------------------------------------

best_run = display_df.iloc[0]   # I am selecting best run

st.success(
    f"Best Model: {best_run['params.algorithm']} "
    f"| Silhouette Score: {round(best_run['metrics.silhouette_score'], 4)}"
)