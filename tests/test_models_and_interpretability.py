"""
Unit tests for XGBoost regression, GroupKFold CV, Optuna tuning, TreeSHAP coalition
aggregation, K-Means/MiniBatchKMeans clustering on SHAP values, and SkopeRules.
"""
import numpy as np
import pandas as pd

from edumetric_kdd.interpretability.shap_values import aggregate_shap_to_original_features, make_shap
from edumetric_kdd.interpretability.skrope_rules import _simplify_conditions, extract_cluster_rules
from edumetric_kdd.models.clustering_kmeans import (
    build_cluster_profiles,
    evaluate_clustering,
    make_kmeans,
    select_optimal_k,
)
from edumetric_kdd.models.regression_xgboost import evaluate_regression
from edumetric_kdd.pipelines.pipeline_data import run_train_test_split
from edumetric_kdd.pipelines.pipeline_encoding import run_encoding_pipeline
from edumetric_kdd.pipelines.pipeline_imputation import run_feature_imputation
from edumetric_kdd.pipelines.pipeline_training import run_clustering_pipeline, run_regression_pipeline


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


def test_kmeans_clustering_k_selection_and_profiles(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify KMeans, MiniBatchKMeans, optimal-k selection, evaluation metrics, and cluster profiles."""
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

    best_k, sweep_df = select_optimal_k(shap_tr, k_range=(3, 4), random_state=42)
    assert best_k in (3, 4)
    assert set(sweep_df.columns) == {"k", "silhouette", "calinski_harabasz", "davies_bouldin", "inertia"}

    cl_res = run_clustering_pipeline(
        X_shap_train=shap_tr,
        X_shap_test=shap_te,
        y_train=y_tr,
        y_test=y_te,
        X_domain_train=X_tr_imp,
        X_domain_test=X_te_imp,
        n_clusters=None,
        k_min=3,
        k_max=4,
        random_state=42,
        log_mlflow=False,
    )
    assert cl_res["algorithm"] == "kmeans"
    assert cl_res["n_clusters"] in (3, 4)
    assert cl_res["train_metrics"]["cluster_train_silhouette_score"] > 0.0
    assert cl_res["test_metrics"]["cluster_test_silhouette_score"] > 0.0
    assert cl_res["test_metrics"]["cluster_test_target_eta_squared"] > 0.1

    profiles = build_cluster_profiles(shap_tr, X_tr_imp, y_tr, cl_res["labels_train"])
    assert len(profiles) == cl_res["n_clusters"]
    ev = evaluate_clustering(shap_te, cl_res["labels_test"], y_target=y_te, log_to_mlflow=False)
    assert ev["target_eta_squared"] > 0.1

    # Also check MiniBatchKMeans mode in run_clustering_pipeline
    cl_mb = run_clustering_pipeline(
        X_shap_train=shap_tr,
        X_shap_test=shap_te,
        y_train=y_tr,
        y_test=y_te,
        n_clusters=3,
        batch=64,
        random_state=42,
        log_mlflow=False,
    )
    assert cl_mb["algorithm"] == "minibatch_kmeans"
    assert cl_mb["n_clusters"] == 3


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
