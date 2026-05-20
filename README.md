# 🚔 PatrolIQ — AI-Powered Crime Pattern Analysis & Patrol Zone Optimization

> Unsupervised machine learning system that clusters 493,372 Chicago crime records into 6 optimized patrol zones using space-time feature engineering and KMeans++.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Project Overview

Police departments typically draw patrol zones based on geography alone — dividing a city into fixed districts regardless of when and where crimes actually occur. This approach ignores temporal patterns and results in mismatched officer deployment: too many officers in quiet zones, not enough in high-density crime windows.

**PatrolIQ** solves this by treating crime as a multidimensional event in space, time, and context — then using unsupervised machine learning to discover natural patrol zones that reflect real crime behavior.

The result: **6 data-driven patrol zones** that ensure 100% coverage of Chicago's grid while aligning patrol density with actual crime concentration.

---

## 🎯 Problem Statement

Law enforcement agencies need a system that can:

- Identify natural crime clusters across space, time, and crime type simultaneously
- Define optimal patrol zones that maximize coverage without leaving any area mathematically excluded
- Reveal temporal operational waves (seasonal, weekly) to guide shift scheduling
- Provide interpretable, defensible zone boundaries backed by statistical validation

---

## 🏆 Final Project Metrics

| Metric | Technical Name | Value |
|--------|---------------|-------|
| Dataset Scale | Total Records Cleaned & Processed | **493,372 rows** |
| Dimensionality | Raw Features → PCA Components | **27 → 5 components** |
| Information Retention | PCA Explained Variance Ratio | **85% of total variance preserved** |
| Optimal Zones | Chosen K via Elbow Method | **K = 6 Patrol Zones** |
| Global Optimization | Final WCSS | **~160,000** (down from ~460,000 at K=2) |
| Separation Quality | Silhouette Score | **0.39** (well-defined cluster cores) |
| Compactness Quality | Davies-Bouldin Index | **0.83** (scores < 1.0 = highly compact zones) |
| Visualization | t-SNE Perplexity | **40** (balanced local/global structure) |

---

## 🗂️ Project Structure

```
PatrolIQ/
│
├── README.md
├── requirements.txt                        # scikit-learn, pandas, matplotlib, etc.
│
├── data/
│   ├── raw/                                # Original Chicago crime dataset (493,372 records)
│   └── processed/                          # Scaled, engineered, PCA-transformed datasets
│
├── notebooks/
│   ├── 01_eda_and_scaling.ipynb            # Exploratory Analysis & Standardization
│   ├── 02_dimensionality_reduction.ipynb   # PCA & t-SNE Implementations
│   └── 03_cluster_modeling.ipynb           # KMeans, Hierarchical & DBSCAN testing
│
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                    # Scaling and preprocessing scripts
│   └── models.py                           # KMeans++ implementation and evaluation
│
└── components_plots/
    ├── elbow_method_plot.png               # Elbow graph showing K=6 selection
    └── tsne_cluster_separation.png         # 2D visualization of the 6 patrol zones
```

---

## 📊 Dataset

**Source:** Chicago Crime Dataset (public city records)  
**Scale:** 493,372 cleaned crime records

### Feature Space (27 Raw Features)

Crime is treated as a multidimensional event across three axes:

| Axis | Features |
|------|----------|
| **Space** | `Latitude`, `Longitude` |
| **Time** | `Hour`, `Day_of_Week`, `Month`, `Is_Weekend` |
| **Context** | `Crime Primary Type`, `Location Description` |

This unified space-time-context representation is what separates PatrolIQ from simple geographic mapping — a crime at 3AM on a weekday in an alley is fundamentally different from a crime at 3PM on a Saturday in a park, even if both happen at the same GPS coordinates.

---

## ⚙️ Engineering Decisions

### 1. Multidimensional Feature Space

Standard crime mapping uses only latitude and longitude. PatrolIQ clusters on 27 features spanning geography, time, and crime context simultaneously. This allows the model to discover zones that are spatially cohesive *and* temporally consistent — zones where crimes happen in similar windows and in similar contexts, not just in similar locations.

### 2. Standardization with StandardScaler

Distance-based algorithms are sensitive to numeric scale. Without scaling, latitude differences (measured in decimal degrees) would be crushed by crime type codes (measured as integers). `StandardScaler` forces all features to mean=0 and variance=1, ensuring that a 5-mile geographic gap and a 5-hour temporal gap are weighted with equal importance. Skipping this step would have let geography dominate the clustering entirely.

### 3. PCA: 27 Features → 5 Components

Running KMeans directly on 27 features risks the **Curse of Dimensionality** — in high-dimensional spaces, distances between all points become similar, making clusters indistinct. PCA reduces 27 features to 5 principal components while retaining 85% of the total variance. This compresses noise, speeds up computation, and gives the clustering algorithm a cleaner signal to work with.

### 4. KMeans++ Initialization

Standard KMeans initializes centroids randomly, which risks getting trapped in **local optima** — poorly placed starting zones that never improve regardless of how many iterations run. `init='k-means++'` uses a probabilistic spread to place the 6 initial centroids as far apart as possible across Chicago's space-time manifold. This guarantees stable, reproducible zone boundaries across different runs.

### 5. K=6 via Elbow Method

The Elbow Method plots WCSS (Within-Cluster Sum of Squares) against K. WCSS drops steeply from K=2 (~460,000) through K=6 (~160,000), then flattens — the "elbow." Choosing K=6 captures the sharpest compression of intra-cluster distances without over-segmenting the city into zones too small for practical patrol deployment.

---

## 🤖 Model Comparison & Selection

| Model | Decision | Reason |
|-------|----------|--------|
| **KMeans++ (K=6) ★** | **Selected** | Guarantees 100% wall-to-wall patrol coverage — no neighborhood is mathematically excluded |
| Agglomerative Hierarchical (Ward's) | Rejected for deployment | Validated zone structure via dendrogram but has O(N²) memory complexity — impractical at 500K rows |
| DBSCAN | Rejected | Labels low-density points as "Noise" — a police department cannot ethically skip patrolling a citizen's crime report |
| Temporal KMeans | Supplementary | Isolated 3 distinct seasonal/weekly operational waves to guide officer shift scheduling |

### Why DBSCAN was specifically rejected

DBSCAN is powerful for finding arbitrary-shaped clusters but fundamentally incompatible with public safety applications. When it labels a sparse neighborhood's crime report as an "outlier" and excludes it from patrol coverage, the algorithm is making a decision with real civic consequences. KMeans guarantees every point belongs to exactly one zone — no citizen is left unpatrolled.

---

## 📈 Evaluation Metrics Explained

**Silhouette Score (0.39):** Measures how much closer each point is to its own cluster versus the nearest other cluster. Range is -1 to 1. A score of 0.39 confirms well-defined zone cores with meaningful separation between patrol zones.

**Davies-Bouldin Index (0.83):** Measures the average ratio of within-cluster scatter to between-cluster separation. Lower is better. A score below 1.0 confirms the zones are highly compact and well-separated — our 0.83 passes this threshold.

**WCSS Drop (~460K → ~160K):** The 65% reduction in within-cluster variance from K=2 to K=6 quantifies how much tighter and more accurate the patrol zone boundaries become with the correct K.

---

## 🧮 Notebooks Walkthrough

**`01_eda_and_scaling.ipynb`** — Exploratory analysis of crime distribution across time, space, and type. StandardScaler applied. Outlier identification.

**`02_dimensionality_reduction.ipynb`** — PCA applied to compress 27 features to 5 components with 85% variance retention. t-SNE (perplexity=40) used to visualize the final clusters in 2D — perplexity=40 chosen to balance preservation of local street-level structure against global city-wide map shape.

**`03_cluster_modeling.ipynb`** — Full model comparison: KMeans++, Agglomerative Hierarchical (dendrogram), DBSCAN, Temporal KMeans. Silhouette and DB Index computed for each. K=6 KMeans++ selected and saved.

---

## 🚀 Getting Started

**Step 1 — Clone the repository:**
```bash
git clone [YOUR_GITHUB_URL]
cd PatrolIQ
```

**Step 2 — Create and activate virtual environment:**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**Step 3 — Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 4 — Run preprocessing pipeline:**
```bash
python src/data_pipeline.py
```

**Step 5 — Run notebooks in order:**
```
notebooks/01_eda_and_scaling.ipynb
notebooks/02_dimensionality_reduction.ipynb
notebooks/03_cluster_modeling.ipynb
```

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.12 |
| ML / Clustering | Scikit-learn (KMeans++, AgglomerativeClustering, DBSCAN) |
| Dimensionality Reduction | PCA, t-SNE (Scikit-learn) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Version Control | Git, GitHub |

---

## ⚠️ Limitations

- Dataset is historical — model reflects past crime patterns, not future shifts in criminal behavior
- KMeans assumes roughly spherical clusters; real geographic crime hotspots may have irregular shapes
- 5 PCA components retain 85% variance — 15% of information is discarded, which may include rare but important crime patterns
- Temporal KMeans identified 3 operational waves but these are not yet integrated into the main spatial zone model
- No real-time data pipeline; retraining is manual

---

## 📋 Deliverables

- [x] EDA and Scaling Notebook
- [x] PCA and t-SNE Dimensionality Reduction Notebook
- [x] Clustering Model Comparison Notebook (KMeans, Hierarchical, DBSCAN)
- [x] Temporal KMeans Analysis
- [x] Elbow Method Plot (K=6 selection)
- [x] t-SNE Cluster Visualization
- [x] Preprocessing Pipeline Script
- [x] README Documentation

---

## 👤 Author

**Gokul**  
GUVI x HCL Tech Certification Program — 2026  
Domain: Public Safety / Urban Analytics / Unsupervised Machine Learning

---

> ⭐ If you found this project useful, give it a star on GitHub!
