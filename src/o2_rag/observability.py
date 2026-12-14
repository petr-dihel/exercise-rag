"""Local MLflow configuration; credentials are never logged."""

import os
from contextlib import contextmanager

from dotenv import load_dotenv

from o2_rag.data import ROOT


def configure(autolog: bool = False) -> None:
    import mlflow
    from mlflow.entities.trace_location import MlflowExperimentLocation

    load_dotenv(ROOT / ".env")
    (ROOT / "outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'outputs/mlflow.db'}"
    )
    experiment = mlflow.set_experiment("o2-store-rag")
    if autolog:
        # Connect Haystack's OpenTelemetry spans and our custom spans into one trace.
        mlflow.tracing.set_destination(MlflowExperimentLocation(experiment.experiment_id))
        mlflow.haystack.autolog()


@contextmanager
def ui_request_trace(name: str, inputs: dict):
    """Start a business trace independent of Gradio's already-returned queue request."""
    import mlflow
    from opentelemetry import context

    token = context.attach(context.Context())
    try:
        with mlflow.start_span(name) as span:
            span.set_inputs(inputs)
            yield span
    finally:
        context.detach(token)
