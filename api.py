"""Score new customers and read prediction and batch history."""

from contextlib import nullcontext
import math
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
import mlflow
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, field_validator

from inference import load_model
from load_inputs import COLUMNS
from synthetic import END_ID, FIRST_ID, synthetic_customer
from tracking import confirmed_trace, prediction_tracking

app = FastAPI(title="Practice 7 Credit Default API")
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(Path(__file__).parent / "artifacts/model.joblib")))
THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.5"))
if not math.isfinite(THRESHOLD) or not 0 < THRESHOLD < 1:
    raise ValueError("DEFAULT_THRESHOLD must be strictly between zero and one")
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

FEATURES = COLUMNS[1:]
FeatureValue = Annotated[int, Field(strict=True, ge=-(2**31), le=2**31 - 1)]
INSERT_INPUT = sql.SQL("""
    INSERT INTO input_data ({columns}) VALUES ({values}) ON CONFLICT (id) DO NOTHING
""").format(
    columns=sql.SQL(", ").join(sql.Identifier(name.lower()) for name in [*COLUMNS, "is_synthetic"]),
    values=sql.SQL(", ").join([sql.Placeholder()] * (len(COLUMNS) + 1)),
)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
    features: dict[str, FeatureValue]

    @field_validator("features")
    @classmethod
    def check_features(cls, features):
        missing = set(FEATURES) - features.keys()
        extra = features.keys() - set(FEATURES)
        if missing or extra:
            raise ValueError(f"Missing features {sorted(missing)}. Unexpected features {sorted(extra)}.")
        return features


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=4, row_factory=dict_row)


@app.get("/health")
def health():
    try:
        with connect() as connection:
            connection.execute("SELECT 1 FROM batch_runs LIMIT 1")
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error
    return {"status": "ok"}


@app.get("/summary")
def summary():
    try:
        with connect() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            runs = connection.execute("""
                SELECT model_version, finished_at, status, rows_scored, duration_seconds, error_type
                FROM batch_runs ORDER BY finished_at DESC LIMIT 30
            """).fetchall()
            latest_model = connection.execute("""
                SELECT model_version FROM batch_runs
                WHERE model_version IS NOT NULL AND status = 'success'
                ORDER BY finished_at DESC LIMIT 1
            """).fetchone()
            inputs = connection.execute("SELECT count(*) AS n FROM input_data").fetchone()["n"]
            try:
                version = load_model(MODEL_PATH).version
            except FileNotFoundError:
                version = latest_model["model_version"] if latest_model else None
            scored = connection.execute(
                "SELECT count(*) AS n FROM predictions WHERE model_version = %s", (version,),
            ).fetchone()["n"]
            quality = connection.execute("""
                SELECT evaluated_at, metrics FROM model_evaluations
                WHERE model_version = %s ORDER BY evaluated_at DESC LIMIT 30
            """, (version,)).fetchall()
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error
    return {"model_version": version, "input_rows": inputs, "scored_rows": scored,
            "batch_runs": runs, "quality_history": quality}


@app.get("/predictions/{snapshot_id}")
def prediction(snapshot_id: int, model_version: str | None = None):
    try:
        with connect() as connection:
            if model_version is None:
                row = connection.execute("""
                    SELECT p.id, p.prediction, p.prediction_timestamp, p.model_version, p.decision_threshold, p.prediction_id
                    FROM predictions p WHERE p.id = %s
                    ORDER BY p.prediction_timestamp DESC, p.model_version LIMIT 1
                """, (snapshot_id,)).fetchone()
            else:
                row = connection.execute("""
                    SELECT id, prediction, prediction_timestamp, model_version, decision_threshold, prediction_id
                    FROM predictions WHERE id = %s AND model_version = %s
                """, (snapshot_id, model_version)).fetchone()
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return prediction_result(row)


def prediction_result(row):
    threshold = row["decision_threshold"]
    predicted_default = row["prediction"] >= threshold if threshold is not None else None
    return {**row, "predicted_default": predicted_default}


@app.get("/synthetic/next")
def next_synthetic():
    try:
        with connect() as connection:
            used = {
                row["id"] for row in connection.execute(
                    "SELECT id FROM input_data WHERE id >= %s AND id < %s", (FIRST_ID, END_ID)
                )
            }
    except psycopg.Error:
        raise HTTPException(status_code=503, detail="Database unavailable") from None
    next_id = next((customer_id for customer_id in range(FIRST_ID, END_ID)
                    if customer_id not in used), None)
    return {"customer": synthetic_customer(next_id) if next_id is not None else None,
            "remaining": END_ID - FIRST_ID - len(used)}


def save_prediction(payload, model, is_synthetic, tracing):
    def span(name, span_type):
        return mlflow.start_span(name, span_type=span_type) if tracing else nullcontext()

    with span("postgres_transaction", "TOOL"):
        try:
            with connect() as connection:
                values = [payload.features[name] for name in FEATURES]
                connection.execute(INSERT_INPUT, (payload.customer_id, *values, is_synthetic))
                stored_input = connection.execute(
                    "SELECT * FROM input_data WHERE id = %s FOR NO KEY UPDATE", (payload.customer_id,),
                ).fetchone()
                if (stored_input["is_synthetic"] != is_synthetic
                    or any(stored_input[name.lower()] != payload.features[name] for name in FEATURES)):
                    raise HTTPException(status_code=409, detail="This customer ID has different stored features")

                existing = connection.execute("""
                    SELECT id, prediction, prediction_timestamp, model_version, decision_threshold, prediction_id
                    FROM predictions WHERE id = %s AND model_version = %s
                """, (payload.customer_id, model.version)).fetchone()
                if existing is None:
                    with span("predict_probability", "CHAIN"):
                        features = [payload.features[name] for name in model.features]
                        probability = float(model.probabilities([features])[0])
                    row = connection.execute("""
                        INSERT INTO predictions (id, prediction, model_version, decision_threshold, prediction_id)
                        VALUES (%s, %s, %s, %s, gen_random_uuid())
                        RETURNING id, prediction, prediction_timestamp, model_version, decision_threshold, prediction_id
                    """, (payload.customer_id, probability, model.version, THRESHOLD)).fetchone()
                elif existing["decision_threshold"] is None:
                    row = connection.execute("""
                        UPDATE predictions SET decision_threshold = %s, prediction_id = gen_random_uuid()
                        WHERE id = %s AND model_version = %s
                        RETURNING id, prediction, prediction_timestamp, model_version, decision_threshold, prediction_id
                    """, (THRESHOLD, payload.customer_id, model.version)).fetchone()
                else:
                    row = existing
        except psycopg.Error:
            raise HTTPException(status_code=503, detail="Could not save the prediction") from None
    return prediction_result(row), existing is not None


@app.post("/predict")
def predict(payload: PredictionInput):
    tracking = prediction_tracking()
    trace = (mlflow.start_span("POST /predict", span_type="CHAIN", trace_destination=tracking[1])
             if tracking else nullcontext())
    with trace as root_span:
        is_synthetic = FIRST_ID <= payload.customer_id < END_ID
        if is_synthetic and payload.features != synthetic_customer(payload.customer_id)["features"]:
            raise HTTPException(status_code=422, detail="This ID is reserved for a synthetic customer")
        model_span = mlflow.start_span("load_model", span_type="TOOL") if root_span else nullcontext()
        with model_span:
            try:
                model = load_model(MODEL_PATH)
            except FileNotFoundError:
                raise HTTPException(status_code=503, detail="Train and export the model before predicting") from None
        if root_span:
            root_span.set_attributes({"model_version": model.version,
                                      "source": "synthetic" if is_synthetic else "submitted"})
        result, reused = save_prediction(payload, model, is_synthetic, root_span is not None)
        if root_span:
            root_span.set_attribute("reused_prediction", reused)
            mlflow.update_current_trace(
                metadata={"prediction_id": str(result["prediction_id"])}
            )
    trace_id = confirmed_trace(tracking[0], root_span) if tracking else None
    return {**result, "reused": reused, "mlflow_trace_id": trace_id}
