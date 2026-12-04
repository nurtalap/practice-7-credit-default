"""Insert feature-only customer snapshots from the preparation notebook."""

import argparse
import os
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from synthetic import END_ID, FIRST_ID


ROOT = Path(__file__).resolve().parent
COLUMNS = [
    "ID", "LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def load_inputs(database_url, csv_path):
    inputs = pd.read_csv(csv_path, usecols=COLUMNS, dtype={c: "int64" for c in COLUMNS})
    if inputs["ID"].duplicated().any():
        raise ValueError("The input CSV must have unique IDs")
    if inputs["ID"].between(FIRST_ID, END_ID - 1).any():
        raise ValueError("This ID range is reserved for the synthetic customer demo")
    query = sql.SQL(
        "INSERT INTO input_data ({}) VALUES ({}) ON CONFLICT (id) DO NOTHING"
    ).format(
        sql.SQL(", ").join(sql.Identifier(column.lower()) for column in COLUMNS),
        sql.SQL(", ").join(sql.Placeholder() for _ in COLUMNS),
    )
    with psycopg.connect(database_url) as connection, connection.cursor() as cursor:
        cursor.executemany(query, inputs[COLUMNS].itertuples(index=False, name=None))
        inserted = cursor.rowcount
    return inserted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "data/input_data.csv")
    args = parser.parse_args()
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        parser.error("set DATABASE_URL to the PostgreSQL connection string")
    print(f"Inserted {load_inputs(database_url, args.csv)} snapshots.")


if __name__ == "__main__":
    main()
