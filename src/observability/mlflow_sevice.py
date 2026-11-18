"""
MLflow tracking and observability service wrapper for EduMetric-KDD.
Handles experiment configuration, run lifecycle, parameter/metric/artifact logging,
and querying best runs.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import mlflow
    import mlflow.sklearn

    HAS_MLFLOW = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    HAS_MLFLOW = False

from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# CLASS
#
########################################################################################################################
class MLFlowHandler:
    """Wrapper around MLflow tracking APIs with safe fallbacks for local and containerized runs."""

    def __init__(
        self,
        experiment_name: str = "edumetric",
        tracking_uri: Optional[str] = None,
    ):
        """
        Initialize MLflow handler.

        Args:
            experiment_name: Name of the experiment in MLflow.
            tracking_uri: URI for MLflow tracking server. Defaults to MLFLOW_TRACKING_URI
                          env var, or a local SQLite backend under data/mlflow.db.
        """
        self.experiment_name = experiment_name
        self.enabled = HAS_MLFLOW

        if not self.enabled:
            logger.warning("MLflow package is not installed; MLflow tracking is disabled.")
            self.tracking_uri = None
            return

        if tracking_uri is None:
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

        if tracking_uri is None:
            project_root = Path(__file__).resolve().parent.parent.parent
            default_db_path = project_root / "data" / "mlflow.db"
            default_db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{default_db_path}"

        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

    @contextmanager
    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        nested: bool = False,
    ) -> Iterator[Optional[Any]]:
        """Context manager to start and cleanly close an MLflow run."""
        if not self.enabled:
            yield None
            return

        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name, tags=tags, nested=nested) as run:
            yield run

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log a dictionary of parameters (truncating values > 500 chars to respect MLflow limits)."""
        if not self.enabled or not params:
            return
        sanitized = {
            str(k): (str(v)[:500] if v is not None else "None")
            for k, v in params.items()
        }
        mlflow.log_params(sanitized)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log a dictionary of numeric metrics."""
        if not self.enabled or not metrics:
            return
        numeric_metrics = {
            str(k): float(v)
            for k, v in metrics.items()
            if v is not None
        }
        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics, step=step)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single numeric metric."""
        if not self.enabled or value is None:
            return
        mlflow.log_metric(str(key), float(value), step=step)

    def set_tags(self, tags: Dict[str, Any]) -> None:
        """Set multiple tags on the active MLflow run."""
        if not self.enabled or not tags:
            return
        mlflow.set_tags({str(k): str(v) for k, v in tags.items()})

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log a local file or directory as an MLflow artifact."""
        if not self.enabled or not os.path.exists(local_path):
            return
        mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def log_dict(self, dictionary: Dict[str, Any], artifact_file: str) -> None:
        """Log a JSON/YAML-serializable dictionary as an MLflow artifact."""
        if not self.enabled:
            return
        mlflow.log_dict(dictionary, artifact_file)

    def log_text(self, text: str, artifact_file: str) -> None:
        """Log raw text as an MLflow artifact."""
        if not self.enabled:
            return
        mlflow.log_text(text, artifact_file)

    def log_model(
        self,
        model: Any,
        artifact_path: str = "model",
        input_example: Optional[Any] = None,
    ) -> None:
        """Log a scikit-learn compatible model to the active MLflow run."""
        if not self.enabled:
            return
        mlflow.sklearn.log_model(model, artifact_path, input_example=input_example)

    def end_run(self) -> None:
        """End the current active MLflow run, if any."""
        if not self.enabled:
            return
        if mlflow.active_run() is not None:
            mlflow.end_run()

    def load_best_params(self, metric_name: str = "score", mode: str = "max") -> Dict[str, Any]:
        """
        Retrieve parameters from the best run based on a metric.

        Args:
            metric_name: Name of the metric to sort by.
            mode: 'max' (higher is better) or 'min' (lower is better).

        Returns:
            Dictionary of parameters from the best run.
        """
        if not self.enabled:
            return {}

        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                return {}

            direction = "DESC" if mode == "max" else "ASC"
            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=[f"metrics.{metric_name} {direction}"],
                max_results=1,
            )

            if runs.empty:
                return {}

            best_run = runs.iloc[0]
            return {
                k.replace("params.", ""): v
                for k, v in best_run.items()
                if k.startswith("params.") and v is not None and str(v) != "nan"
            }
        except Exception as e:
            logger.error("Error retrieving best params from MLflow: %s", e)
            return {}


def log_active_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    Convenience helper to log metrics to whatever MLflow run is currently active,
    without requiring an explicit MLFlowHandler reference.
    """
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    numeric_metrics = {str(k): float(v) for k, v in metrics.items() if v is not None}
    if numeric_metrics:
        mlflow.log_metrics(numeric_metrics, step=step)


def log_active_params(params: Dict[str, Any]) -> None:
    """Convenience helper to log params to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    sanitized = {str(k): (str(v)[:500] if v is not None else "None") for k, v in params.items()}
    if sanitized:
        mlflow.log_params(sanitized)


def log_active_artifact(local_path: str, artifact_path: Optional[str] = None) -> None:
    """Convenience helper to log a local file artifact to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None or not os.path.exists(local_path):
        return
    mlflow.log_artifact(local_path, artifact_path=artifact_path)



def log_active_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    Convenience helper to log metrics to whatever MLflow run is currently active,
    without requiring an explicit MLFlowHandler reference.
    """
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    numeric_metrics = {str(k): float(v) for k, v in metrics.items() if v is not None}
    if numeric_metrics:
        mlflow.log_metrics(numeric_metrics, step=step)


def log_active_params(params: Dict[str, Any]) -> None:
    """Convenience helper to log params to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    sanitized = {str(k): (str(v)[:500] if v is not None else "None") for k, v in params.items()}
    if sanitized:
        mlflow.log_params(sanitized)


def log_active_artifact(local_path: str, artifact_path: Optional[str] = None) -> None:
    """Convenience helper to log a local file artifact to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None or not os.path.exists(local_path):
        return
    mlflow.log_artifact(local_path, artifact_path=artifact_path)