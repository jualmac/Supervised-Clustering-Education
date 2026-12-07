# 06 — Rule Extraction (SkopeRules)

While SHAP centroids explain *why* clusters differ mathematically, policymakers and educators need actionable, plain-domain descriptions. This stage trains a native scikit-learn **SkopeRules** rule extractor (one-vs-rest per cluster) on the **original-unit imputed features** to produce concise, Apriori-style conjunctive rules characterizing each school cluster.

## Source Modules

- `src/edumetric_kdd/interpretability/skrope_rules.py` — `Rule`, `SkopeRulesClassifier`, `_simplify_conditions`, `_compute_rule_metrics`, `_jaccard_features`
- `src/edumetric_kdd/pipelines/pipeline_interpretability.py` — `run_skrope_pipeline`

---

## Step-by-Step Process

### 1. One-vs-Rest Binary Framing
- For each discovered cluster $c \in \{0, \dots, k-1\}$, constructs a binary target $y_c = \mathbb{I}[\text{cluster} = c]$.
- Uses the leak-free original-unit DataFrames (`X_train_imp`, `X_test_imp` from `FeatureDomainImputer`) so thresholds are directly interpretable (e.g., `QT_SALAS_UTILIZADAS > 8 AND IN_LABORATORIO_INFORMATICA <= 0`).

### 2. Ensemble Tree-Path Generation (`SkopeRulesClassifier`)
- Fits bagged `DecisionTreeClassifier` / `ExtraTreesClassifier` ensembles (`n_estimators=30`, `max_depth=(2, 3, 4)`, `max_samples=0.8`, `max_features=0.8`) on the training split.
- Extracts root-to-leaf decision paths from positive-class leaves as candidate conjunctive rules.

### 3. Condition Simplification & Deduplication
- **Interval Tightening (`_simplify_conditions`):** Collapses repeated splits on the same feature into its tightest `(lower, upper)` bounds, discards contradictory intervals (`lb >= ub`), and sorts clauses deterministically.
- **Threshold Filtering:** Retains rules meeting minimum precision (`--rule-precision-min`, default `0.50`) and minimum recall (`--rule-recall-min`, default `0.05`) on training data.
- **Semantic Deduplication (`_jaccard_features`):** Removes redundant rules whose feature-set Jaccard similarity exceeds the deduplication threshold, keeping the highest-performing representative.

### 4. Train & Held-Out Test Evaluation (`_compute_rule_metrics`)
Every retained `Rule` is evaluated on both train and unseen test schools across six association/classification metrics:
- **Precision:** $P(y_c = 1 \mid \text{rule matches})$
- **Recall:** $P(\text{rule matches} \mid y_c = 1)$
- **F1-score:** Harmonic mean of precision and recall
- **Support:** $P(\text{rule matches} \land y_c = 1)$
- **Coverage:** $P(\text{rule matches})$
- **Lift:** $\text{Precision} / P(y_c = 1)$

### 5. Logged Artifacts & Skip Option
- Logs structured rule dictionaries (JSON) and formatted plain-text rule reports to MLflow, along with aggregate train/test rule metrics (`rules_total_count`, `rules_clusters_with_rules`, `rules_{train,test}_mean_{precision,recall,f1,lift}`).
- Can be bypassed on fast runs with `--skip-rules`.

---

## Reference Results (Latest Logged Run)

- **Clusters with rules:** `3 / 3` (`30` rules total)
- **Train mean metrics:** Precision `0.8663` | Recall `0.8811` | F1 `0.8702` | Lift `5.62`
- **Held-out test mean metrics:** Precision `0.8604` | Recall `0.8831` | F1 `0.8680` | Lift `5.70`

---

*Previous: [05 — Supervised Clustering (K-Means)](05_supervised_clustering_kmeans.md) | Next: [07 — Observability & Orchestration](07_observability_and_orchestration.md)*
