# 05 — Supervised Clustering (K-Means)

Rather than clustering raw infrastructure features (where irrelevant variables carry the same weight as high-impact drivers), EduMetric-KDD applies **Supervised Clustering** on the **unscaled TreeSHAP contribution matrix**. Because every SHAP value is expressed in target units (points of `VL_NOTA_MEDIA`), Euclidean distance in SHAP space groups schools that share *similar predictive mechanisms and performance drivers*.

## Source Modules

- `src/edumetric_kdd/models/clustering_kmeans.py` — `make_kmeans`, `select_optimal_k`, `evaluate_clustering`, `build_cluster_profiles`
- `src/edumetric_kdd/pipelines/pipeline_training.py` — `run_clustering_pipeline`

---

## Step-by-Step Process

### 1. Why Unscaled SHAP Space?
- SHAP matrices are **intentionally NOT standardized** to unit variance before clustering (`make_kmeans`).
- Preserving natural SHAP magnitudes ensures that high-impact educational drivers dominate Euclidean distances while near-zero-impact features naturally contribute almost nothing.

### 2. Automatic Optimal-$k$ Selection (`select_optimal_k`)
- If `--n-clusters` is not passed on the CLI, sweeps $k \in \{3, 4, 5, 6, 7\}$ on the training SHAP matrix.
- For each candidate $k$, fits `KMeans` (or `MiniBatchKMeans` when `--batch <size>` is set, with `n_init=10`) and records:
  - Sampled **Silhouette Score** (`silhouette_sample_size=10000`)
  - **Calinski-Harabasz Index**
  - **Davies-Bouldin Index**
  - **Inertia**
- Selects the $k$ maximizing the Silhouette score.

### 3. Model Fit & Out-of-Sample Assignment (`run_clustering_pipeline`)
- Fits the final `KMeans` / `MiniBatchKMeans` model strictly on the training SHAP matrix (`X_shap_train`).
- Assigns cluster labels to the held-out test set (`X_shap_test`) via `.predict()` without refitting, allowing unbiased generalization checks.

### 4. Internal & Target-Coherence Evaluation (`evaluate_clustering`)
Evaluates both train and test assignments across two dimensions:
- **Internal Geometry & Balance:**
  - `silhouette_score` (sampled up to `12,000` rows)
  - `calinski_harabasz_score`, `davies_bouldin_score`, `inertia`
  - `min_cluster_share`, `max_cluster_share`, and `normalized_cluster_entropy` ($H / \ln k \in [0, 1]$)
- **Supervised Target Coherence (against `VL_NOTA_MEDIA`):**
  - `target_eta_squared` ($\eta^2 = SS_{\text{between}} / SS_{\text{total}}$, variance of SAEB scores explained by cluster membership)
  - `target_anova_f` (one-way ANOVA F-statistic across cluster target distributions)
  - `target_cluster_spread` ($\max_c \bar{y}_c - \min_c \bar{y}_c$)

### 5. Cluster Profiling (`build_cluster_profiles`)
- Combines SHAP centroids, original-unit domain feature summaries (`X_domain`), and target distributions per cluster, identifying the top $N$ (`top_n_drivers=8`) SHAP drivers characterizing each cluster.
- Logs cluster profiles JSON, diagnostic plots, and the fitted clustering model to MLflow.

---

## Reference Results (Latest Logged Run)

| Metric | Train | Held-Out Test |
| :--- | :---: | :---: |
| **Selected $k$** | `3` | `3` |
| **Silhouette Score** | `0.3153` | `0.3096` |
| **Calinski-Harabasz** | `39,030.8` | `9,730.2` |
| **Davies-Bouldin** | `1.1689` | `1.1764` |
| **Normalized Entropy** | `0.7999` | `0.7973` |
| **Min / Max Cluster Share** | `6.86%` / `55.40%` | `6.61%` / `54.99%` |
| **Target $\eta^2$** | `0.2645` | `0.2645` |
| **Target Cluster Spread** | `0.9894` | `0.9936` |
| **Target ANOVA F** | `16,242.1` | `4,056.0` |

---

*Previous: [04 — Explainability (TreeSHAP)](04_explainability_treeshap.md) | Next: [06 — Rule Extraction (SkopeRules)](06_rule_extraction_skoperules.md)*
