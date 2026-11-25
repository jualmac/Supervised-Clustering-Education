"""
Native scikit-learn implementation of the SkopeRules algorithm for extracting
interpretable Apriori-style logical rules from Supervised SHAP Clusters.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from observability.mlflow_sevice import (
    log_active_dict,
    log_active_metrics,
    log_active_text,
)
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# RULE DATA STRUCTURE & HELPERS
#
########################################################################################################################
@dataclass(frozen=True)
class Rule:
    """Single interpretable conjunctive decision rule with association/classification metrics."""

    antecedent: str
    conditions: Tuple[Tuple[str, str, float], ...]
    precision: float
    recall: float
    f1: float
    support: float
    coverage: float
    lift: float
    n_matched: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "antecedent": self.antecedent,
            "conditions": [
                {"feature": feat, "op": op, "threshold": round(float(thr), 6)}
                for feat, op, thr in self.conditions
            ],
            "precision": round(float(self.precision), 4),
            "recall": round(float(self.recall), 4),
            "f1": round(float(self.f1), 4),
            "support": round(float(self.support), 4),
            "coverage": round(float(self.coverage), 4),
            "lift": round(float(self.lift), 4),
            "n_matched": int(self.n_matched),
        }


def _simplify_conditions(
    raw_conditions: Sequence[Tuple[str, str, float]],
) -> Tuple[Tuple[str, str, float], ...]:
    """
    Collapse repeated bounds on the same feature into tightest (lower, upper) intervals
    and sort deterministically by feature name and operator.
    """
    bounds: Dict[str, Dict[str, Optional[float]]] = {}
    for feat, op, thr in raw_conditions:
        entry = bounds.setdefault(feat, {"gt": None, "le": None})
        if op == "<=":
            entry["le"] = thr if entry["le"] is None else min(entry["le"], thr)
        else:
            entry["gt"] = thr if entry["gt"] is None else max(entry["gt"], thr)

    simplified: List[Tuple[str, str, float]] = []
    for feat in sorted(bounds.keys()):
        lb = bounds[feat]["gt"]
        ub = bounds[feat]["le"]
        if lb is not None and ub is not None and lb >= ub:
            return tuple()
        if lb is not None:
            simplified.append((feat, ">", round(float(lb), 4)))
        if ub is not None:
            simplified.append((feat, "<=", round(float(ub), 4)))
    return tuple(simplified)


def _format_antecedent(conditions: Sequence[Tuple[str, str, float]]) -> str:
    parts = []
    for feat, op, thr in conditions:
        if float(thr).is_integer():
            parts.append(f"{feat} {op} {int(thr)}")
        else:
            parts.append(f"{feat} {op} {thr:.3f}")
    return " AND ".join(parts)


def _evaluate_rule_mask(
    X_arr: np.ndarray,
    col_to_idx: Dict[str, int],
    conditions: Sequence[Tuple[str, str, float]],
) -> np.ndarray:
    mask = np.ones(X_arr.shape[0], dtype=bool)
    for feat, op, thr in conditions:
        col_vals = X_arr[:, col_to_idx[feat]]
        if op == "<=":
            mask &= col_vals <= thr
        else:
            mask &= col_vals > thr
    return mask


def _compute_rule_metrics(
    mask: np.ndarray,
    y_bin: np.ndarray,
    base_rate: float,
) -> Dict[str, float]:
    n_total = len(y_bin)
    n_matched = int(mask.sum())
    if n_matched == 0 or n_total == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0.0,
            "coverage": 0.0,
            "lift": 0.0,
            "n_matched": 0,
        }

    tp = int((mask & (y_bin == 1)).sum())
    n_pos = int((y_bin == 1).sum())
    precision = tp / n_matched
    recall = tp / n_pos if n_pos > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    support = tp / n_total
    coverage = n_matched / n_total
    lift = (precision / base_rate) if base_rate > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "support": float(support),
        "coverage": float(coverage),
        "lift": float(lift),
        "n_matched": n_matched,
    }


def _jaccard_features(c1: Sequence[Tuple[str, str, float]], c2: Sequence[Tuple[str, str, float]]) -> float:
    s1 = {f for f, _, _ in c1}
    s2 = {f for f, _, _ in c2}
    if not s1 and not s2:
        return 1.0
    return len(s1 & s2) / len(s1 | s2)


########################################################################################################################
#
# SKOPERULES CLASSIFIER
#
########################################################################################################################
class SkopeRulesClassifier(BaseEstimator):
    """
    Ensemble tree-path rule extractor and deduplicator (SkopeRules pattern)
    compatible with modern scikit-learn versions.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: Sequence[int] = (2, 3, 4),
        max_samples: float = 0.8,
        max_features: float = 0.8,
        precision_min: float = 0.50,
        recall_min: float = 0.05,
        max_depth_duplication: Optional[int] = 2,
        jaccard_threshold: float = 0.75,
        max_rules: int = 12,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_samples = max_samples
        self.max_features = max_features
        self.precision_min = precision_min
        self.recall_min = recall_min
        self.max_depth_duplication = max_depth_duplication
        self.jaccard_threshold = jaccard_threshold
        self.max_rules = max_rules
        self.random_state = random_state

    def _extract_tree_paths(
        self,
        tree_estimator: DecisionTreeClassifier,
        feature_names: Sequence[str],
        base_rate: float,
    ) -> List[Tuple[Tuple[str, str, float], ...]]:
        tree = tree_estimator.tree_
        paths: List[Tuple[Tuple[str, str, float], ...]] = []

        def recurse(node_id: int, current_conds: List[Tuple[str, str, float]]) -> None:
            values = tree.value[node_id][0]
            total = float(values.sum())
            pos_ratio = float(values[1] / total) if len(values) > 1 and total > 0 else 0.0

            if current_conds and pos_ratio > base_rate:
                simp = _simplify_conditions(current_conds)
                if simp:
                    paths.append(simp)

            feat_idx = int(tree.feature[node_id])
            if feat_idx >= 0:
                feat_name = feature_names[feat_idx]
                thr = float(tree.threshold[node_id])
                recurse(int(tree.children_left[node_id]), current_conds + [(feat_name, "<=", thr)])
                recurse(int(tree.children_right[node_id]), current_conds + [(feat_name, ">", thr)])

        recurse(0, [])
        return paths

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        df_X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_ = list(df_X.columns)
        self.col_to_idx_ = {c: i for i, c in enumerate(self.feature_names_)}
        X_arr = df_X.to_numpy(dtype=np.float64)
        y_bin = np.asarray(y, dtype=int).ravel()
        base_rate = float(np.mean(y_bin)) if len(y_bin) > 0 else 0.0
        self.base_rate_ = base_rate

        candidate_set: set[Tuple[Tuple[str, str, float], ...]] = set()
        for depth_idx, depth in enumerate(self.max_depth):
            seed = self.random_state + depth_idx * 17
            bag = BaggingClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=depth,
                    min_samples_leaf=max(10, int(0.005 * len(y_bin))),
                    class_weight="balanced",
                    random_state=seed,
                ),
                n_estimators=self.n_estimators,
                max_samples=self.max_samples,
                max_features=self.max_features,
                random_state=seed,
                n_jobs=-1,
            )
            bag.fit(X_arr, y_bin)
            for est, feat_indices in zip(bag.estimators_, bag.estimators_features_):
                sub_names = [self.feature_names_[i] for i in feat_indices]
                for conds in self._extract_tree_paths(est, sub_names, base_rate):
                    candidate_set.add(conds)

            et = ExtraTreesClassifier(
                n_estimators=max(10, self.n_estimators // 2),
                max_depth=depth,
                min_samples_leaf=max(10, int(0.005 * len(y_bin))),
                bootstrap=True,
                max_samples=self.max_samples,
                max_features=self.max_features,
                class_weight="balanced",
                random_state=seed + 101,
                n_jobs=-1,
            )
            et.fit(X_arr, y_bin)
            for est in et.estimators_:
                for conds in self._extract_tree_paths(est, self.feature_names_, base_rate):
                    candidate_set.add(conds)

        scored_strict: List[Rule] = []
        scored_fallback: List[Rule] = []
        for conds in candidate_set:
            mask = _evaluate_rule_mask(X_arr, self.col_to_idx_, conds)
            m = _compute_rule_metrics(mask, y_bin, base_rate)
            rule = Rule(
                antecedent=_format_antecedent(conds),
                conditions=conds,
                precision=m["precision"],
                recall=m["recall"],
                f1=m["f1"],
                support=m["support"],
                coverage=m["coverage"],
                lift=m["lift"],
                n_matched=int(m["n_matched"]),
            )
            if rule.precision >= self.precision_min and rule.recall >= self.recall_min:
                scored_strict.append(rule)
            elif rule.lift > 1.1 and rule.recall >= max(0.01, self.recall_min * 0.4):
                scored_fallback.append(rule)

        self.strict_threshold_met_ = len(scored_strict) > 0
        pool = scored_strict if scored_strict else scored_fallback
        pool.sort(key=lambda r: (r.f1, r.precision, r.lift), reverse=True)

        selected: List[Rule] = []
        for candidate in pool:
            is_duplicate = False
            for existing in selected:
                if _jaccard_features(candidate.conditions, existing.conditions) >= self.jaccard_threshold:
                    if self.max_depth_duplication is not None:
                        diff_count = len(
                            {f for f, _, _ in candidate.conditions}
                            ^ {f for f, _, _ in existing.conditions}
                        )
                        if diff_count <= self.max_depth_duplication:
                            is_duplicate = True
                            break
                    else:
                        is_duplicate = True
                        break
            if not is_duplicate:
                selected.append(candidate)
                if len(selected) >= self.max_rules:
                    break

        self.rules_: List[Rule] = selected
        return self

    def score_top_rules(self, X: pd.DataFrame) -> np.ndarray:
        df_X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_arr = df_X.to_numpy(dtype=np.float64)
        scores = np.zeros(len(df_X), dtype=np.float64)
        for rule in self.rules_:
            mask = _evaluate_rule_mask(X_arr, self.col_to_idx_, rule.conditions)
            scores[mask] = np.maximum(scores[mask], rule.precision)
        return scores

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.score_top_rules(X) >= threshold).astype(int)

    def evaluate_rules_on_data(self, X_eval: pd.DataFrame, y_eval: np.ndarray) -> List[Dict[str, Any]]:
        df_X = X_eval if isinstance(X_eval, pd.DataFrame) else pd.DataFrame(X_eval)
        X_arr = df_X.to_numpy(dtype=np.float64)
        y_bin = np.asarray(y_eval, dtype=int).ravel()
        base_rate = float(np.mean(y_bin)) if len(y_bin) > 0 else 0.0

        eval_list: List[Dict[str, Any]] = []
        for rule in self.rules_:
            mask = _evaluate_rule_mask(X_arr, self.col_to_idx_, rule.conditions)
            m = _compute_rule_metrics(mask, y_bin, base_rate)
            eval_list.append({
                "antecedent": rule.antecedent,
                **{k: round(float(v), 4) if k != "n_matched" else int(v) for k, v in m.items()},
            })
        return eval_list


def make_skrules(**kwargs) -> SkopeRulesClassifier:
    """Factory function instantiating SkopeRulesClassifier."""
    return SkopeRulesClassifier(**kwargs)


########################################################################################################################
#
# MULTI-CLUSTER RULE EXTRACTION
#
########################################################################################################################
def extract_cluster_rules(
    X_train_domain: pd.DataFrame,
    labels_train: np.ndarray,
    X_test_domain: Optional[pd.DataFrame] = None,
    labels_test: Optional[np.ndarray] = None,
    precision_min: float = 0.50,
    recall_min: float = 0.05,
    n_estimators: int = 30,
    max_rules: int = 10,
    random_state: int = 42,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Fit one-vs-rest SkopeRulesClassifiers on original-scale domain features for every
    discovered Supervised Cluster, evaluate extracted Apriori-style rules on both
    train and held-out test splits, and log structured rules & metrics to MLflow.
    """
    unique_clusters = sorted(int(c) for c in np.unique(labels_train))
    cluster_rules_map: Dict[str, Any] = {}
    all_train_rules: List[Rule] = []
    all_test_evals: List[Dict[str, Any]] = []

    md_lines = [
        "# SkopeRules Cluster Characterization Report",
        "",
        f"Clusters analyzed: {len(unique_clusters)} | Train rows: {len(X_train_domain):,}",
        "",
    ]

    for cluster_id in unique_clusters:
        y_tr_bin = (np.asarray(labels_train) == cluster_id).astype(int)
        clf = make_skrules(
            n_estimators=n_estimators,
            precision_min=precision_min,
            recall_min=recall_min,
            max_rules=max_rules,
            random_state=random_state + cluster_id,
        )
        clf.fit(X_train_domain, y_tr_bin)
        all_train_rules.extend(clf.rules_)

        test_evals: List[Dict[str, Any]] = []
        if X_test_domain is not None and labels_test is not None:
            y_te_bin = (np.asarray(labels_test) == cluster_id).astype(int)
            test_evals = clf.evaluate_rules_on_data(X_test_domain, y_te_bin)
            all_test_evals.extend(test_evals)

        cluster_key = f"cluster_{cluster_id}"
        cluster_rules_map[cluster_key] = {
            "cluster_id": cluster_id,
            "train_prevalence": round(float(np.mean(y_tr_bin)), 4),
            "strict_threshold_met": clf.strict_threshold_met_,
            "n_rules": len(clf.rules_),
            "train_rules": [r.to_dict() for r in clf.rules_],
            "test_evaluation": test_evals,
        }

        md_lines.append(f"## Cluster {cluster_id} (prevalence: {np.mean(y_tr_bin):.1%}, rules: {len(clf.rules_)})")
        md_lines.append("")
        if not clf.rules_:
            md_lines.append("_No rules met the minimum lift/support criteria._")
        else:
            md_lines.append("| # | Rule (Antecedent) | Train Prec | Train Rec | Train Lift | Test Prec | Test Lift |")
            md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
            for idx, rule in enumerate(clf.rules_, start=1):
                te_prec = f"{test_evals[idx - 1]['precision']:.3f}" if idx - 1 < len(test_evals) else "N/A"
                te_lift = f"{test_evals[idx - 1]['lift']:.2f}" if idx - 1 < len(test_evals) else "N/A"
                md_lines.append(
                    f"| {idx} | `{rule.antecedent}` | {rule.precision:.3f} | {rule.recall:.3f} | {rule.lift:.2f} | {te_prec} | {te_lift} |"
                )
        md_lines.append("")

    clusters_with_rules = sum(1 for v in cluster_rules_map.values() if v["n_rules"] > 0)
    summary_metrics: Dict[str, float] = {
        "rules_total_count": float(len(all_train_rules)),
        "rules_clusters_with_rules": float(clusters_with_rules),
        "rules_train_mean_precision": float(np.mean([r.precision for r in all_train_rules])) if all_train_rules else 0.0,
        "rules_train_mean_recall": float(np.mean([r.recall for r in all_train_rules])) if all_train_rules else 0.0,
        "rules_train_mean_f1": float(np.mean([r.f1 for r in all_train_rules])) if all_train_rules else 0.0,
        "rules_train_mean_lift": float(np.mean([r.lift for r in all_train_rules])) if all_train_rules else 0.0,
    }
    if all_test_evals:
        summary_metrics.update({
            "rules_test_mean_precision": float(np.mean([e["precision"] for e in all_test_evals])),
            "rules_test_mean_recall": float(np.mean([e["recall"] for e in all_test_evals])),
            "rules_test_mean_f1": float(np.mean([e["f1"] for e in all_test_evals])),
            "rules_test_mean_lift": float(np.mean([e["lift"] for e in all_test_evals])),
        })

    if log_to_mlflow:
        log_active_metrics(summary_metrics)
        log_active_dict({"metrics": summary_metrics, "clusters": cluster_rules_map}, "rules/cluster_skope_rules.json")
        log_active_text("\n".join(md_lines), "rules/cluster_skope_rules.md")

    logger.info(
        "SkopeRules extracted %d rules across %d/%d clusters | train_prec=%.3f, train_lift=%.2f",
        len(all_train_rules),
        clusters_with_rules,
        len(unique_clusters),
        summary_metrics["rules_train_mean_precision"],
        summary_metrics["rules_train_mean_lift"],
    )
    return {
        "clusters": cluster_rules_map,
        "metrics": summary_metrics,
        "report_markdown": "\n".join(md_lines),
    }
