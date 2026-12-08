# 08 — Evaluation Metrics Reference

This document explains every evaluation metric computed and logged to MLflow across the four modeling stages of **EduMetric-KDD**: **Regression (XGBoost)**, **Explainability (TreeSHAP)**, **Supervised Clustering (K-Means)**, and **Rule Extraction (SkopeRules)**.

For each metric, it lists the MLflow key, what it measures, its valid range, whether higher or lower is better, and how to interpret it in the context of predicting school-level SAEB scores (`VL_NOTA_MEDIA`, typically on a `0–10` scale).

---

## 1. Regression Metrics (XGBoost)

**Source:** `src/edumetric_kdd/models/regression_xgboost.py` (`evaluate_regression`, `cross_validate_regressor`)  
**MLflow Prefixes:** `baseline_test_` (mean-prediction dummy), `train_`, `test_`, `cv_<metric>_mean` / `cv_<metric>_std` (5-fold `GroupKFold`).

| Metric | MLflow Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **RMSE** | `rmse` | Root Mean Squared Error: $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ | $[0, +\infty)$ | **Lower ↓** | In `VL_NOTA_MEDIA` points. Penalizes large errors more heavily than MAE. Primary optimization metric (used by Optuna). |
| **MSE** | `mse` | Mean Squared Error: $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | $[0, +\infty)$ | **Lower ↓** | Squared version of RMSE (squared score points); less intuitive in units, useful for variance comparisons. |
| **MAE** | `mae` | Mean Absolute Error: $\frac{1}{n}\sum \|y_i - \hat{y}_i\|$ | $[0, +\infty)$ | **Lower ↓** | Average absolute error in `VL_NOTA_MEDIA` points. Less sensitive to outliers than RMSE. |
| **MedAE** | `medae` | Median Absolute Error: $\text{median}(\|y_i - \hat{y}_i\|)$ | $[0, +\infty)$ | **Lower ↓** | Error for the "typical" school; completely robust to extreme outlier schools. If `MedAE << MAE`, a small tail of outliers is pulling up the mean error. |
| **MAPE** | `mape` | Mean Absolute Percentage Error: $\frac{1}{n}\sum \frac{\|y_i - \hat{y}_i\|}{\|y_i\|}$ | $[0, +\infty)$ | **Lower ↓** | Relative error as a fraction (e.g., `0.085` = `8.5%` average percentage error). |
| **$R^2$** | `r2` | Coefficient of Determination: $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | $(-\infty, 1]$ | **Higher ↑** | Fraction of `VL_NOTA_MEDIA` variance explained by the model. `0.0` equals the mean-prediction baseline; `< 0` is worse than predicting the mean; `1.0` is perfect. |
| **Explained Variance** | `explained_variance` | $1 - \frac{\text{Var}(y - \hat{y})}{\text{Var}(y)}$ | $(-\infty, 1]$ | **Higher ↑** | Like $R^2$, but ignores systematic constant bias in predictions. If `explained_variance ≈ r2`, predictions are unbiased. |
| **Max Error** | `max_error` | Worst-case single-school residual: $\max_i \|y_i - \hat{y}_i\|$ | $[0, +\infty)$ | **Lower ↓** | Highlights the single largest miss in the split (useful for spotting data anomalies or extreme schools). |
| **Pearson $r$** | `pearson_r` | Linear correlation between $y$ and $\hat{y}$ | $[-1, 1]$ | **Higher ↑** | Measures ranking/linear alignment between actual and predicted scores (`1.0` = perfect positive linear correlation). |

---

## 2. Explainability Metrics (TreeSHAP)

**Source:** `src/edumetric_kdd/interpretability/shap_values.py` (`make_shap`)  
**MLflow Prefixes:** `shap_train_`, `shap_test_`.

| Metric | MLflow Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Base Value** | `base_value` | Expected model prediction $E[f(X)]$ | Target scale | Diagnostic | Average predicted `VL_NOTA_MEDIA` across the training set; starting point before adding feature SHAP contributions. |
| **Max Additivity Error** | `additivity_max_error` | $\max_i \|(\text{base} + \sum_j \phi_{ij}) - \hat{y}_i\|$ | $[0, +\infty)$ | **Lower ↓** | Sanity check for exact Shapley additivity after aggregating One-Hot dummies back to parent features. Should be near floating-point zero (`< 1e-4`). |
| **Mean Additivity Error** | `additivity_mean_error` | $\frac{1}{n}\sum_i \|(\text{base} + \sum_j \phi_{ij}) - \hat{y}_i\|$ | $[0, +\infty)$ | **Lower ↓** | Average reconstruction error; should be near `0`. |
| **Top-1 Importance Share** | `top1_importance_share` | Share of total $\sum_j \text{mean}(\|\phi_j\|)$ held by the #1 feature | $[0, 1]$ | Diagnostic | Detects single-feature dominance (e.g., if one geographic ID accounts for >50% of all explanation mass). |
| **Top-10 Importance Share** | `top10_importance_share` | Combined share of total mean `\|SHAP\|` held by the top 10 features | $[0, 1]$ | Diagnostic | Measures how concentrated vs. distributed feature importance is across the model. |
| **Active Features** | `n_active_features` | Count of parent features with $\text{mean}(\|\phi_j\|) > 10^{-6}$ | $[0, p]$ | Diagnostic | How many input features actually contributed to tree splits. |
| **SHAP Samples** | `n_samples` | Number of rows explained in that split | $[1, N]$ | Diagnostic | Matches full split size unless capped with `--max-shap-samples`. |

---

## 3. Supervised Clustering Metrics (K-Means on SHAP)

**Source:** `src/edumetric_kdd/models/clustering_kmeans.py` (`select_optimal_k`, `evaluate_clustering`)  
**MLflow Prefixes:** `cluster_train_`, `cluster_test_`.

Clustering is evaluated along **three** axes: geometric separation in SHAP space, cluster size balance, and how well clusters separate actual SAEB scores (`VL_NOTA_MEDIA`).

### 3.1 Internal Geometry (in SHAP Space)

| Metric | MLflow Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Silhouette Score** | `silhouette_score` | Mean $\frac{b(i) - a(i)}{\max(a(i), b(i))}$ comparing intra-cluster distance $a(i)$ to nearest-other-cluster distance $b(i)$ | $[-1, 1]$ | **Higher ↑** | **Primary $k$-selection metric.** `> 0.5` strong structure, `0.25–0.5` reasonable/moderate separation (typical for high-dimensional tabular SHAP), `≈ 0` overlapping clusters, `< 0` misassigned points. Sampled up to `12,000` rows. |
| **Calinski-Harabasz (CH)** | `calinski_harabasz_score` | Ratio of between-cluster dispersion to within-cluster dispersion (variance ratio) | $[0, +\infty)$ | **Higher ↑** | Larger values indicate denser, better-separated clusters. Scales with sample size $N$, so compare across runs/values of $k$ on the **same** split (train CH is ~4× test CH simply because train has 4× more rows). |
| **Davies-Bouldin (DB)** | `davies_bouldin_score` | Average similarity between each cluster and its most similar neighbor (ratio of within-cluster scatter to centroid distance) | $[0, +\infty)$ | **Lower ↓** | `0` is ideal (zero overlap). Values around `1.0–1.5` indicate moderate separation; values `> 2.0` suggest heavily overlapping clusters. |
| **Inertia (WCSS)** | `inertia` | Within-Cluster Sum of Squares: $\sum_i \|x_i - \mu_{c(i)}\|^2$ | $[0, +\infty)$ | **Lower ↓** | K-Means training objective. Always decreases monotonically as $k$ grows — look for an "elbow" in `k_selection_curve.png` rather than the raw minimum. Logged for train only. |

### 3.2 Cluster Balance

| Metric | MLflow Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Number of Clusters** | `n_clusters` | Selected or fixed $k$ | $[2, +\infty)$ | Context | Auto-selected in `[3..7]` via Silhouette unless `--n-clusters` is set. |
| **Normalized Cluster Entropy** | `normalized_cluster_entropy` | Shannon entropy of cluster proportions divided by $\ln(k)$ | $[0, 1]$ | **Higher ↑** *(toward 1)* | Measures size balance. `1.0` = perfectly equal cluster sizes; near `0` = degenerate clustering where one cluster holds almost all schools. |
| **Min / Max Cluster Share** | `min_cluster_share`, `max_cluster_share` | Fraction of schools in the smallest and largest cluster | $(0, 1]$ | Diagnostic | Guardrail against tiny outlier clusters (e.g., `min_cluster_share < 0.01`) or one mega-cluster swallowing >80% of the data. |

### 3.3 Supervised Target Coherence (Against `VL_NOTA_MEDIA`)

Because K-Means runs on SHAP values (not raw features), these metrics verify that the discovered clusters actually correspond to **meaningfully different SAEB performance tiers**.

| Metric | MLflow Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Target Eta-Squared ($\eta^2$)** | `target_eta_squared` | $SS_{\text{between}} / SS_{\text{total}}$: fraction of `VL_NOTA_MEDIA` variance explained by cluster membership alone | $[0, 1]$ | **Higher ↑** | Analogous to $R^2$ using only the cluster ID. Note its practical ceiling is the regression model's $R^2$ (e.g., $\eta^2 = 0.26$ when regression $R^2 = 0.45$ means just 3 discrete clusters capture >55% of the model's explainable signal). |
| **Target Cluster Spread** | `target_cluster_spread` | $\max_c \bar{y}_c - \min_c \bar{y}_c$ | $[0, +\infty)$ | **Higher ↑** | Gap in mean `VL_NOTA_MEDIA` between the highest-performing and lowest-performing clusters (in SAEB score points, e.g., `~1.0` point). |
| **Target ANOVA $F$** | `target_anova_f` | One-way ANOVA $F$-statistic testing whether cluster mean SAEB scores differ | $[0, +\infty)$ | **Higher ↑** | Large values confirm that performance differences across clusters are statistically real, not noise. Scales with $N$, so compare within the same split. |

---

## 4. Rule Extraction Metrics (SkopeRules)

**Source:** `src/edumetric_kdd/interpretability/skrope_rules.py` (`_compute_rule_metrics`, `extract_cluster_rules`)  
**MLflow Keys:** `rules_total_count`, `rules_clusters_with_rules`, `rules_train_mean_*`, `rules_test_mean_*` (plus per-rule values in `rules/cluster_skope_rules.json` and `rules/cluster_skope_rules.md`).

Each rule is a human-readable conjunction (e.g., `CO_UF <= 29 AND QT_PC_ALUNO_TOTAL <= 5`) evaluated one-vs-rest for membership in a specific cluster $C$.

| Metric | Key | What It Evaluates | Range | Direction | Notes / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Precision** | `precision` | $P(C \mid \text{rule}) = \frac{TP}{TP + FP}$ | $[0, 1]$ | **Higher ↑** | Of all schools matching the rule, what fraction actually belong to cluster $C$? Filtered by `--rule-precision-min` (default `0.50`). |
| **Recall** | `recall` | $P(\text{rule} \mid C) = \frac{TP}{TP + FN}$ | $[0, 1]$ | **Higher ↑** | What fraction of cluster $C$ is captured by this single rule? Filtered by `--rule-recall-min` (default `0.05`). |
| **F1 Score** | `f1` | Harmonic mean $\frac{2 \cdot \text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$ | $[0, 1]$ | **Higher ↑** | Balances rule purity (precision) against how much of the cluster it explains (recall). |
| **Lift** | `lift` | $\frac{\text{Precision}}{P(C)}$ (precision divided by cluster base rate) | $[0, +\infty)$ | **Higher ↑** | How many times more likely a school matching the rule is to belong to cluster $C$ compared to random chance. `1.0` = no better than random; `> 2.0` = strong enrichment; `> 5.0` = very strong. |
| **Support** | `support` | $P(\text{rule} \cap C) = \frac{TP}{N}$ | $[0, 1]$ | Context | Fraction of the **entire dataset** that both matches the rule and belongs to cluster $C$. |
| **Coverage** | `coverage` | $P(\text{rule}) = \frac{TP + FP}{N}$ | $[0, 1]$ | Context | Fraction of the entire dataset matched by the rule's antecedent (regardless of cluster). |
| **Rule Counts** | `rules_total_count`, `rules_clusters_with_rules` | Total extracted rules and how many clusters got at least one rule | $[0, \infty)$ | Diagnostic | Ideally `rules_clusters_with_rules == n_clusters` so every discovered cluster has interpretable rules. |

---

## 5. Quick Guide: How to Read a Run at a Glance

1. **Did the regressor learn real signal without overfitting?**
   - Check `test_rmse < baseline_test_rmse` and `test_r2 > 0`.
   - Compare `train_r2`, `cv_r2_mean`, and `test_r2`: a small gap (`< 0.05–0.10`) means good generalization; a huge gap means overfitting (try `--tune` or lower `max_depth`).
2. **Are SHAP explanations trustworthy?**
   - Check `shap_train_additivity_max_error < 1e-4` and `shap_test_additivity_max_error < 1e-4`.
3. **Are the clusters meaningful and stable out-of-sample?**
   - Check **stability:** `cluster_test_silhouette_score ≈ cluster_train_silhouette_score` and `cluster_test_target_eta_squared ≈ cluster_train_target_eta_squared`.
   - Check **balance:** `normalized_cluster_entropy` reasonably high (e.g., `> 0.6`) and no tiny degenerate `min_cluster_share`.
   - Check **usefulness:** `target_eta_squared` and `target_cluster_spread` confirm the clusters separate genuinely different school performance profiles.
4. **Do the SkopeRules generalize to unseen schools?**
   - Compare `rules_train_mean_precision` / `rules_train_mean_lift` against `rules_test_mean_precision` / `rules_test_mean_lift`. Close values mean the extracted domain rules describe real, stable school profiles rather than training-set noise.

---

*Previous: [07 — Observability & Orchestration](07_observability_and_orchestration.md)*
