"""Run a credit-default prediction batch once or every five minutes."""

import argparse
import hashlib
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql

from inference import decode_model
from tracking import track


ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def score_batches(database_url, artifact, version, chunk_size, stats):
    model = decode_model(artifact)
    features = model.features
    select = sql.SQL("""
        SELECT i.id, {features}
        FROM input_data i
        WHERE NOT EXISTS (
            SELECT 1 FROM predictions p
            WHERE p.id = i.id AND p.model_version = %s
        )
        ORDER BY i.id
        LIMIT %s
        FOR UPDATE OF i SKIP LOCKED
    """).format(features=sql.SQL(", ").join(
        sql.Identifier("i", feature.lower()) for feature in features
    ))
    insert = """
        INSERT INTO predictions (id, prediction, model_version)
        VALUES (%s, %s, %s)
        ON CONFLICT (id, model_version) DO NOTHING
    """
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        while True:
            with connection.transaction(), connection.cursor() as cursor:
                cursor.execute(select, (version, chunk_size))
                rows = cursor.fetchall()
                if not rows:
                    break
                probabilities = model.probabilities([row[1:] for row in rows])
                cursor.executemany(insert, [
                    (row[0], float(probability), version)
                    for row, probability in zip(rows, probabilities, strict=True)
                ])
                inserted = cursor.rowcount
            stats["rows_scored"] += inserted


def run_batch(database_url, model_path, chunk_size):
    started_at = datetime.now(timezone.utc)
    started = time.monotonic()
    run_id = uuid4()
    version = None
    stats = {"rows_scored": 0}
    status = "success"
    error_type = None
    try:
        artifact = model_path.read_bytes()
        version = "sha256-" + hashlib.sha256(artifact).hexdigest()
        score_batches(database_url, artifact, version, chunk_size, stats)
    except Exception as error:
        status = "failed"
        error_type = type(error).__name__
        raise
    finally:
        duration = time.monotonic() - started
        stats["duration_seconds"] = duration
        stats["success"] = int(status == "success")
        try:
            with psycopg.connect(database_url, connect_timeout=5) as connection:
                connection.execute(
                    """
                    INSERT INTO batch_runs
                        (run_id, model_version, started_at, rows_scored, duration_seconds, status, error_type)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (run_id, version, started_at, stats["rows_scored"], duration, status, error_type),
                )
        except psycopg.Error:
            LOG.warning("Could not persist batch telemetry", exc_info=True)
        tags = {"batch_run_id": str(run_id), "model_version": version or "unavailable",
                "status": status}
        if error_type:
            tags["error_type"] = error_type
        track("Practice 7 - batch health", "batch-score", stats, tags=tags,
              failed=status == "failed")
        LOG.info("model=%s rows_scored=%d duration_seconds=%.2f status=%s",
                 version, stats["rows_scored"], duration, status)
    return stats["rows_scored"]


def positive_integer(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/model.joblib")
    parser.add_argument("--chunk-size", type=positive_integer, default=1000)
    parser.add_argument("--interval-seconds", type=positive_integer, default=300)
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        parser.error("set DATABASE_URL to the PostgreSQL connection string")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.schedule:
        run_batch(database_url, args.model, args.chunk_size)
        return
    try:
        while True:
            started = time.monotonic()
            try:
                run_batch(database_url, args.model, args.chunk_size)
            except Exception:
                LOG.exception("Batch failed. The scheduler will retry on the next run.")
            time.sleep(max(0, args.interval_seconds - (time.monotonic() - started)))
    except KeyboardInterrupt:
        LOG.info("Scheduler stopped")


if __name__ == "__main__":
    main()
