"""Evaluate stored model predictions once labels become available."""

import argparse
import hashlib
import logging
import os
from pathlib import Path
import time

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from batch_predict import positive_integer
from quality import evaluate
from tracking import track

LOG = logging.getLogger(__name__)
TARGET = "default payment next month"


def monitor(database_url, outcomes_path, model_path):
    if not model_path.is_file() or not outcomes_path.is_file():
        LOG.info("Waiting for a trained model and observed outcomes")
        return
    version = "sha256-" + hashlib.sha256(model_path.read_bytes()).hexdigest()
    observed = pd.read_csv(outcomes_path, usecols=["ID", TARGET], dtype="int64")
    if observed["ID"].duplicated().any() or not observed[TARGET].isin([0, 1]).all():
        raise ValueError("Expected unique outcome IDs and binary labels")
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        rows = connection.execute(
            """
            SELECT p.id, p.prediction FROM predictions p JOIN input_data i ON i.id = p.id
            WHERE p.model_version = %s AND i.is_synthetic = FALSE ORDER BY p.id
            """,
            (version,),
        ).fetchall()
        if not rows:
            LOG.info("Waiting for predictions eligible for evaluation")
            return
        scores = pd.DataFrame(rows, columns=["ID", "probability"])
        matched = scores.merge(observed, on="ID", validate="one_to_one")
        if matched.empty:
            LOG.info("Waiting for predictions with observed outcomes")
            return
        evaluation_input = f"{len(scores)}\n" + matched[["ID", TARGET]].to_csv(index=False)
        outcomes_hash = hashlib.sha256(evaluation_input.encode()).hexdigest()
        metrics = evaluate(matched["ID"], matched[TARGET], matched["probability"])
        metrics["label_coverage"] = len(matched) / len(scores)
        inserted = connection.execute(
            """
            INSERT INTO model_evaluations (model_version, outcomes_hash, metrics)
            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING evaluated_at
            """,
            (version, outcomes_hash, Jsonb(metrics)),
        ).fetchone()
    if inserted:
        track("Practice 7 - quality monitoring", "observed-outcomes", metrics,
              tags={"model_version": version, "outcomes_hash": outcomes_hash})
        LOG.info("model=%s metrics=%s", version, metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, default=Path("data/holdout_outcomes.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--interval-seconds", type=positive_integer, default=300)
    args = parser.parse_args()
    database_url = os.environ["DATABASE_URL"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.schedule:
        monitor(database_url, args.outcomes, args.model)
        return
    while True:
        started = time.monotonic()
        try:
            monitor(database_url, args.outcomes, args.model)
        except Exception:
            LOG.exception("Quality evaluation failed")
        time.sleep(max(0, args.interval_seconds - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
