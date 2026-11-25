"""
Unit tests for XGBoost regression, GroupKFold CV, Optuna tuning, TreeSHAP coalition
aggregation, K-Means/E-Means clustering with Hungarian alignment, and SkopeRules.
"""
import numpy as np
import pandas as pd

from interpretability.shap_values import aggregate_shap_to_original_features, make_shap
from interpretability.skrope_rules import _simplify_conditions, extract_cluster_rules
from models.clustering_emeans import EMeansClustering, compute_fuzzy_metrics, make_emeans
from models.clustering_kmeans import (
    align_and_compare_clusterings,
    evaluate_clustering,
    make_kmeans,
    select_optimal_k,
)
from models.regression_xgboost import evaluate_regression
from pipelines.pipeline_data import run_train_test_split
from pipelines.pipeline_encoding import run_encoding_pipeline
from pipelines.pipeline_imputation import run_feature_imputation
from pipelines.pipeline_training import run_clustering_pipeline, run_regression_pipeline


def _prepare_splits(synthetic_modeling_df: pd.DataFrame):
    X_tr, X_te, y_tr, y_te = run_train_test_split(synthetic_modeling_df, test_size=0.2, random_state=42)
    idx_cols = ["CO_ENTIDADE", "NU_ANO_CENSO"]
    X_tr = X_tr.set_index(idx_cols)
    X_te = X_te.set_index(idx_cols)
    y_tr.index = X_tr.index
    y_te.index = X_te.index
    groups_tr = pd.Series(X_tr.index.get_level_values("CO_ENTIDADE"), index=X_tr.index)
    X_tr_imp, X_te_imp, _ = run_feature_imputation(X_tr, X_te)
    prep = run_encoding_pipeline(columns=list(X_tr.columns), target_column="VL_NOTA_MEDIA")
    return X_tr, X_te, y_tr, y_te, groups_tr, X_tr_imp, X_te_imp, prep


def test_regression_metrics_cv_and_optuna(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify exact regression metric math plus GroupKFold CV and Optuna tuning pipeline."""
    exact_m = evaluate_regression(
        y_true=np.array([1.0, 2.0, 3.0, 4.0]),
        y_pred=np.array([1.0, 2.0, 3.0, 4.0]),
        prefix="chk_",
        log_to_mlflow=False,
    )
    assert exact_m["chk_rmse"] == 0.0
    assert exact_m["chk_mae"] == 0.0
    assert exact_m["chk_r2"] == 1.0
    assert exact_m["chk_pearson_r"] == 1.0

    X_tr, X_te, y_tr, y_te, groups_tr, _, _, prep = _prepare_splits(synthetic_modeling_df)
    reg_res = run_regression_pipeline(
        preprocessor=prep,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        groups_train=groups_tr,
        tune=True,
        n_trials=2,
        cv_splits=3,
        random_state=42,
        log_mlflow=False,
    )
    assert reg_res["test_metrics"]["test_rmse"] < reg_res["baseline_metrics"]["baseline_test_rmse"]
    assert reg_res["test_metrics"]["test_r2"] > 0.4
    assert "cv_rmse_mean" in reg_res["cv_metrics"]
    assert len(reg_res["best_params"]) > 0


def test_shap_coalition_aggregation_and_additivity(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify prefix-collision protection and Shapley additivity with & without SelectKBest."""
    dummy_enc = pd.DataFrame({
        "IN_QUADRA_ESPORTES_0.0": [0.1, 0.2],
        "IN_QUADRA_ESPORTES_COBERTA_1.0": [0.5, -0.3],
    })
    agg = aggregate_shap_to_original_features(
        dummy_enc,
        original_features=["IN_QUADRA_ESPORTES", "IN_QUADRA_ESPORTES_COBERTA"],
        low_card_categorical_cols=["IN_QUADRA_ESPORTES", "IN_QUADRA_ESPORTES_COBERTA"],
    )
    assert np.allclose(agg["IN_QUADRA_ESPORTES"], [0.1, 0.2])
    assert np.allclose(agg["IN_QUADRA_ESPORTES_COBERTA"], [0.5, -0.3])

    X_tr, X_te, y_tr, y_te, groups_tr, _, _, prep = _prepare_splits(synthetic_modeling_df)
    reg_res = run_regression_pipeline(
        preprocessor=prep,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        groups_train=groups_tr,
        tune=False,
        cv_splits=2,
        use_feature_selection=True,
        n_features=25,
        random_state=42,
        log_mlflow=False,
    )
    shap_res = make_shap(
        fitted_pipeline=reg_res["pipeline"],
        X_data=X_te,
        random_state=42,
        log_to_mlflow=False,
        generate_plots=False,
    )
    assert list(shap_res["shap_original_df"].columns) == list(X_te.columns)
    assert shap_res["metrics"]["shap_additivity_max_error"] < 1e-3


def test_kmeans_emeans_and_hungarian_head_to_head(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify KMeans, MiniBatchKMeans, EMeans fuzzy indices, Hungarian alignment, and head-to-head."""
    # Exact permutation recovery unit check for align_and_compare_clusterings
    rng = np.random.default_rng(7)
    X_toy = np.vstack([
        rng.normal(0.0, 0.1, size=(30, 4)),
        rng.normal(3.0, 0.1, size=(30, 4)),
        rng.normal(-3.0, 0.1, size=(30, 4)),
    ])
    em_toy = EMeansClustering(n_clusters=3, random_state=7).fit(X_toy)
    perm_labels = np.array([2, 0, 1])[em_toy.labels_]
    comp_toy = align_and_compare_clusterings(
        labels_km_train=perm_labels,
        labels_em_train=em_toy.labels_,
        em_model=em_toy,
        log_to_mlflow=False,
    )
    assert comp_toy["metrics"]["h2h_train_exact_agreement"] == 1.0
    assert np.isclose(comp_toy["metrics"]["h2h_train_ari"], 1.0)

    # MiniBatch & full KMeans + EMeans on real SHAP space
    X_tr, X_te, y_tr, y_te, groups_tr, X_tr_imp, X_te_imp, prep = _prepare_splits(synthetic_modeling_df)
    reg_res = run_regression_pipeline(
        preprocessor=prep,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        groups_train=groups_tr,
        tune=False,
        cv_splits=2,
        random_state=42,
        log_mlflow=False,
    )
    shap_tr = make_shap(reg_res["pipeline"], X_tr, log_to_mlflow=False, generate_plots=False)["shap_original_df"]
    shap_te = make_shap(reg_res["pipeline"], X_te, log_to_mlflow=False, generate_plots=False)["shap_original_df"]

    mb = make_kmeans(n_clusters=3, batch=64, random_state=42)
    assert len(np.unique(mb.fit_predict(shap_tr.to_numpy()))) == 3

    em = make_emeans(n_clusters=3, random_state=42).fit(shap_tr.to_numpy())
    proba = em.predict_proba(shap_te.to_numpy())
    assert np.allclose(proba.sum(axis=1), 1.0)
    f_metrics = compute_fuzzy_metrics(proba, prefix="t_")
    assert 0.3 < f_metrics["t_fpc"] <= 1.0
    assert f_metrics["t_partition_entropy"] >= 0.0

    best_k, sweep_df = select_optimal_k(shap_tr, k_range=(3, 4), include_emeans=True, random_state=42)
    assert best_k in (3, 4)
    assert "emeans_silhouette" in sweep_df.columns

    cl_both = run_clustering_pipeline(
        X_shap_train=shap_tr,
        X_shap_test=shap_te,
        y_train=y_tr,
        y_test=y_te,
        X_domain_train=X_tr_imp,
        X_domain_test=X_te_imp,
        method="both",
        primary_method="auto",
        n_clusters=3,
        random_state=42,
        log_mlflow=False,
    )
    assert "kmeans" in cl_both["models"] and "emeans" in cl_both["models"]
    assert cl_both["comparison"]["winners"]["overall_winner"] in ("kmeans", "emeans")
    assert 0.0 <= cl_both["comparison"]["metrics"]["h2h_test_exact_agreement"] <= 1.0
    ev = evaluate_clustering(shap_te, cl_both["labels_test"], y_target=y_te, log_to_mlflow=False)
    assert ev["target_eta_squared"] > 0.1


def test_skoperules_condition_simplification_and_extraction(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify condition interval tightening and multi-cluster SkopeRules train/test metrics."""
    simplified = _simplify_conditions([("QT_SALAS", ">", 2.0), ("QT_SALAS", ">", 5.0), ("QT_SALAS", "<=", 12.0)])
    assert simplified == (("QT_SALAS", ">", 5.0), ("QT_SALAS", "<=", 12.0))
    assert _simplify_conditions([("QT_SALAS", ">", 10.0), ("QT_SALAS", "<=", 5.0)]) == ()

    X_tr, X_te, y_tr, y_te, groups_tr, X_tr_imp, X_te_imp, prep = _prepare_splits(synthetic_modeling_df)
    reg_res = run_regression_pipeline(
        preprocessor=prep,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        groups_train=groups_tr,
        tune=False,
        cv_splits=2,
        random_state=42,
        log_mlflow=False,
    )
    shap_tr = make_shap(reg_res["pipeline"], X_tr, log_to_mlflow=False, generate_plots=False)["shap_original_df"]
    shap_te = make_shap(reg_res["pipeline"], X_te, log_to_mlflow=False, generate_plots=False)["shap_original_df"]
    cl_res = run_clustering_pipeline(
        X_shap_train=shap_tr,
        X_shap_test=shap_te,
        y_train=y_tr,
        y_test=y_te,
        method="kmeans",
        n_clusters=3,
        random_state=42,
        log_mlflow=False,
    )

    rules_res = extract_cluster_rules(
        X_train_domain=X_tr_imp,
        labels_train=cl_res["labels_train"],
        X_test_domain=X_te_imp,
        labels_test=cl_res["labels_test"],
        precision_min=0.5,
        recall_min=0.05,
        n_estimators=15,
        max_rules=5,
        random_state=42,
        log_to_mlflow=False,
    )
    assert rules_res["metrics"]["rules_total_count"] > 0
    assert rules_res["metrics"]["rules_train_mean_lift"] > 1.0
    assert "rules_test_mean_precision" in rules_res["metrics"]
