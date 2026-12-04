"""Record metrics when a tracking server is configured."""

from functools import lru_cache
import logging
import os

LOG = logging.getLogger(__name__)


def track(experiment, run_name, metrics, *, params=None, tags=None, artifact=None, failed=False):
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow

        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
            if params:
                mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if artifact:
                mlflow.log_artifact(str(artifact))
            if failed:
                mlflow.end_run(status="FAILED")
            return run.info.run_id
    except Exception:
        LOG.warning("Could not record the %s run in MLflow", experiment, exc_info=True)


# Traces are separate from the aggregate training and batch runs.
PREDICTION_EXPERIMENT = "Practice 7 - online predictions"


def prediction_tracking():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return None
    try:
        return _prediction_tracking(uri)
    except Exception:
        LOG.warning("Could not open the MLflow prediction experiment", exc_info=True)
        return None


@lru_cache(maxsize=1)
def _prediction_tracking(uri):
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    from mlflow.tracing.destination import MlflowExperiment

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(PREDICTION_EXPERIMENT)
    if experiment:
        experiment_id = experiment.experiment_id
    else:
        try:
            experiment_id = client.create_experiment(PREDICTION_EXPERIMENT)
        except MlflowException:
            experiment = client.get_experiment_by_name(PREDICTION_EXPERIMENT)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    return client, MlflowExperiment(experiment_id=experiment_id)


def confirmed_trace(client, span):
    if span is None:
        return None
    try:
        if client.get_trace(span.trace_id, display=False) is not None:
            return span.trace_id
    except Exception:
        LOG.warning("Could not verify the exported prediction trace", exc_info=True)
    return None
