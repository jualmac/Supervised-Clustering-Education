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
import inspect
import math
import os
import sys
import urllib.request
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
# HELPERS
#
########################################################################################################################
def _default_sqlite_uri() -> str:
    project_root = Path(__file__).resolve().parent.parent.parent
    default_db_path = project_root / "data" / "mlflow.db"
    default_db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{default_db_path}"


def _is_http_uri_reachable(uri: str, timeout: float = 2.0) -> bool:
    if not uri.startswith(("http://", "https://")):
        return True
    base = uri.rstrip("/")
    for suffix in ("/health", "/"):
        try:
            with urllib.request.urlopen(f"{base}{suffix}", timeout=timeout) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def _log_sklearn_model_compat(
    model: Any,
    artifact_name: str = "model",
    input_example: Optional[Any] = None,
) -> None:
    if not HAS_MLFLOW:
        return
    sig_params = inspect.signature(mlflow.sklearn.log_model).parameters
    kwargs: Dict[str, Any] = {}
    if input_example is not None:
        kwargs["input_example"] = input_example
    if "serialization_format" in sig_params:
        kwargs["serialization_format"] = "cloudpickle"
    if "name" in sig_params:
        mlflow.sklearn.log_model(model, name=artifact_name, **kwargs)
    else:
        mlflow.sklearn.log_model(model, artifact_path=artifact_name, **kwargs)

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
            tracking_uri = _default_sqlite_uri()
        elif tracking_uri.startswith(("http://", "https://")) and not _is_http_uri_reachable(tracking_uri):
            fallback_uri = _default_sqlite_uri()
            logger.warning(
                "MLflow server at '%s' is unreachable; falling back to local SQLite backend '%s'.",
                tracking_uri,
                fallback_uri,
            )
            tracking_uri = fallback_uri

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

        if not nested and mlflow.active_run() is not None:
            logger.warning("Closing pre-existing active MLflow run before starting '%s'.", run_name)
            mlflow.end_run()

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
        """Log a dictionary of finite numeric metrics."""
        if not self.enabled or not metrics:
            return
        numeric_metrics = {}
        for k, v in metrics.items():
            if v is not None:
                val = float(v)
                if math.isfinite(val):
                    numeric_metrics[str(k)] = val
        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics, step=step)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single finite numeric metric."""
        if not self.enabled or value is None:
            return
        val = float(value)
        if math.isfinite(val):
            mlflow.log_metric(str(key), val, step=step)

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
        _log_sklearn_model_compat(model, artifact_name=artifact_path, input_example=input_example)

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


def has_active_run() -> bool:
    """Return True if MLflow is available and a run is currently active."""
    return bool(HAS_MLFLOW and mlflow.active_run() is not None)


def log_active_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    Convenience helper to log finite metrics to whatever MLflow run is currently active,
    without requiring an explicit MLFlowHandler reference.
    """
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    numeric_metrics: Dict[str, float] = {}
    for k, v in metrics.items():
        if v is not None:
            val = float(v)
            if math.isfinite(val):
                numeric_metrics[str(k)] = val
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


def log_active_dict(dictionary: Dict[str, Any], artifact_file: str) -> None:
    """Convenience helper to log a JSON-serializable dictionary to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    mlflow.log_dict(dictionary, artifact_file)


def log_active_text(text: str, artifact_file: str) -> None:
    """Convenience helper to log raw text to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    mlflow.log_text(text, artifact_file)


def log_active_figure(figure: Any, artifact_file: str) -> None:
    """Convenience helper to log a matplotlib/plotly figure to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    mlflow.log_figure(figure, artifact_file)


def log_active_model(
    model: Any,
    name: str = "regression_model",
    input_example: Optional[Any] = None,
) -> None:
    """Convenience helper to log a scikit-learn model/pipeline to the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    _log_sklearn_model_compat(model, artifact_name=name, input_example=input_example)


def log_active_tags(tags: Dict[str, Any]) -> None:
    """Convenience helper to set tags on the currently active MLflow run."""
    if not HAS_MLFLOW or mlflow.active_run() is None or not tags:
        return
    mlflow.set_tags({str(k): str(v) for k, v in tags.items()})
