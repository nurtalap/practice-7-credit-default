"""Run against a freshly initialized Practice 7 stack after the notebooks."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import unittest

from mlflow import MlflowClient
import psycopg
import requests
from streamlit.testing.v1 import AppTest


BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"
EXPERIMENT = "Practice 7 - online predictions"


class OnlinePredictionTest(unittest.TestCase):
    def test_streamlit_post_persistence_tracing_and_retry(self):
        first = requests.get(f"{BASE_URL}/synthetic/next", timeout=5).json()
        customer = first["customer"]
        customer_id = customer["customer_id"]
        self.assertGreater(first["remaining"], 1)
        baseline = requests.get(f"{BASE_URL}/summary", timeout=5).json()

        page = AppTest.from_file(str(DASHBOARD), default_timeout=35).run()
        self.assertFalse(page.exception)
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertTrue(any(metric.label == "Default probability" for metric in page.metric))
        self.assertTrue(any(metric.label == "Predicted class" for metric in page.metric))
        trace_id = page.code[0].value

        stored = requests.get(f"{BASE_URL}/predictions/{customer_id}", timeout=5)
        stored.raise_for_status()
        result = stored.json()
        self.assertEqual(result["id"], customer_id)
        self.assertTrue(0 <= result["prediction"] <= 1)
        self.assertEqual(result["predicted_default"], result["prediction"] >= result["decision_threshold"])

        def post_customer():
            response = requests.post(f"{BASE_URL}/predict", json=customer, timeout=25)
            response.raise_for_status()
            return response.json()

        with ThreadPoolExecutor(max_workers=2) as executor:
            retries = list(executor.map(lambda _: post_customer(), range(2)))
        for retry in retries:
            self.assertTrue(retry["reused"])
            self.assertEqual(retry["prediction"], result["prediction"])
            self.assertEqual(retry["prediction_timestamp"], result["prediction_timestamp"])
            self.assertEqual(retry["prediction_id"], result["prediction_id"])
            self.assertNotEqual(retry["mlflow_trace_id"], trace_id)

        client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
        experiment = client.get_experiment_by_name(EXPERIMENT)
        trace = client.get_trace(trace_id, display=False)
        self.assertEqual(trace.info.experiment_id, experiment.experiment_id)
        self.assertEqual(trace.info.trace_metadata["prediction_id"], result["prediction_id"])
        self.assertEqual({span.name for span in trace.data.spans},
                         {"POST /predict", "load_model", "postgres_transaction", "predict_probability"})
        self.assertFalse(trace.data.spans[0].get_attribute("reused_prediction"))
        self.assertEqual(trace.data.spans[0].get_attribute("source"), "synthetic")

        with psycopg.connect(os.environ["DATABASE_URL"]) as db:
            self.assertEqual(db.execute(
                "SELECT is_synthetic FROM input_data WHERE id = %s", (customer_id,),
            ).fetchone(), (True,))
            self.assertEqual(db.execute(
                "SELECT count(*) FROM predictions WHERE id = %s", (customer_id,),
            ).fetchone(), (1,))

        after = requests.get(f"{BASE_URL}/summary", timeout=5).json()
        self.assertEqual(after["input_rows"], baseline["input_rows"] + 1)
        self.assertEqual(after["scored_rows"], baseline["scored_rows"] + 1)
        self.assertEqual(after["quality_history"], baseline["quality_history"])
        next_customer = requests.get(f"{BASE_URL}/synthetic/next", timeout=5).json()
        self.assertEqual(next_customer["remaining"], first["remaining"] - 1)
        self.assertNotEqual(next_customer["customer"]["customer_id"], customer_id)

        regular = {**customer, "customer_id": customer_id + 1000}
        original = requests.post(f"{BASE_URL}/predict", json=regular, timeout=25)
        original.raise_for_status()
        self.assertFalse(original.json()["reused"])
        changed = {**regular, "features": {**regular["features"], "LIMIT_BAL": 50_000}}
        self.assertEqual(requests.post(f"{BASE_URL}/predict", json=changed, timeout=25).status_code, 409)
        invalid = {**regular, "features": {}}
        self.assertEqual(requests.post(f"{BASE_URL}/predict", json=invalid, timeout=25).status_code, 422)


if __name__ == "__main__":
    unittest.main()
