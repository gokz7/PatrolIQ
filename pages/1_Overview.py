import streamlit as st   # I am importing streamlit to build the UI page

st.title("PatrolIQ Project Overview")   # I am setting the title for overview page

st.markdown("""
### Crime Intelligence System Summary

This system analyzes 500,000 Chicago crime records using:

- Geographic Clustering (KMeans K = 6 for patrol zones)
- Temporal Clustering (KMeans K = 3)
- Dimensionality Reduction (PCA and t-SNE)
- MLflow Experiment Tracking
- Production Model Registry Deployment

The objective is to support operational patrol allocation using interpretable clustering.
""")   # I am summarizing the complete pipeline so my mentor understands the system clearly