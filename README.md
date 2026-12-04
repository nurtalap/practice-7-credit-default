# Practical Task 7 · Credit default prediction

This project trains four classifiers on the [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), deploys one model, and supports both scheduled batch scoring and on-demand prediction.

## How predictions move through the project

```mermaid
flowchart LR
    Streamlit -->|"New customer"| API["FastAPI POST /predict"]
    API --> Model["Saved model"]
    Batch["Scheduled batch worker"] --> Model
    API --> DB["PostgreSQL"]
    Batch <-->|"Inputs and predictions"| DB
    API --> Traces["MLflow traces"]
```

For batch scoring, notebook 03 loads `data/input_data.csv` into PostgreSQL's `input_data` table. Each row has an ID and 19 model features. The worker reads unscored rows and writes the default probability, timestamp, and model version to `predictions`. An online request saves its input and its prediction together. A score already saved for that customer and model version is available immediately to both the API and the dashboard.

| Local file | Role |
| --- | --- |
| `data/train.csv` | Labeled training data used in notebook 02 |
| `data/input_data.csv` | Feature-only holdout snapshots loaded into PostgreSQL |
| `data/holdout_outcomes.csv` | Actual outcomes joined to scores for evaluation |
| `artifacts/model.joblib` | Trained model used by FastAPI and the batch worker |

## Model selection

| Candidate | What it tests |
| --- | --- |
| Logistic regression | A linear baseline with standardized inputs |
| Decision tree | Nonlinear rules with a shallow, readable tree |
| Random forest | Whether averaging multiple trees improves the results |
| XGBoost | Whether sequentially boosted trees improve the results |

The notebook selects the candidate that captures the most defaults when reviewing the top 10% of accounts in validation. Lower Brier score and higher ROC-AUC break ties. It then refits the candidates on the full training set and reports their performance on a separate holdout. The recent-payment-delay rule is an additional comparison at the same review capacity.

## Run the project

Open the project folder in Jupyter with a Python 3.12 kernel and start Docker Desktop. Run the notebooks in order.

1. `00_setup.ipynb` installs dependencies, starts PostgreSQL and MLflow, and applies the schema migration.
2. `01_data_preparation.ipynb` loads the UCI workbook, splits the labeled data, plots training-set EDA, and exports the feature-only scoring CSV.
3. `02_model_and_evaluation.ipynb` compares four models, logs the results in MLflow, and exports the chosen model.
4. `03_batch_verification.ipynb` loads the 6,000 holdout snapshots and verifies initial scoring, repeated batch runs, and evaluation.
5. `04_online_prediction.ipynb` starts the remaining services, sends a synthetic customer through FastAPI, and checks the PostgreSQL row and MLflow trace.

For an existing Practice 7 installation, copy the updated project files into the same project directory while keeping the generated `artifacts/` and `data/` folders. Run **00** to apply the schema migration and **04** to rebuild the application. Reuse the existing model if `artifacts/model.joblib` is already present.

| Component | Local access |
| --- | --- |
| Streamlit dashboard | [http://localhost:8501](http://localhost:8501) |
| FastAPI interactive docs | [http://localhost:8000/docs](http://localhost:8000/docs) |
| MLflow | [http://localhost:5000](http://localhost:5000) |
| PostgreSQL | Port 5433 on your machine |

## Score a new customer

In Streamlit, open **Predict** and click **Predict next customer**. Streamlit fetches the next unused customer from a deterministic pool of 100 synthetic feature rows and submits it to `POST /predict`. FastAPI applies the deployed model immediately and commits the input and prediction in the same PostgreSQL transaction. Streamlit shows the default probability, the label at the saved threshold, and the confirmed MLflow trace ID.

The demo uses a 0.50 threshold by default. Set `DEFAULT_THRESHOLD` in the API service environment to change the threshold for future predictions. A repeated request for an identical customer and model version returns the existing prediction. A request that changes an existing customer’s features returns HTTP 409.

The online experiment, **Practice 7 - online predictions**, has a **Traces** tab. Each accepted request has a root span and timed stages for loading the model, scoring when needed, and the PostgreSQL transaction. The trace's `prediction_id` metadata matches the saved prediction UUID. If MLflow is unavailable, PostgreSQL can still save the prediction and Streamlit reports that the trace could not be confirmed.

| API endpoint | Purpose |
| --- | --- |
| `GET /health` | Check database readiness |
| `GET /synthetic/next` | Get the next unused synthetic customer and an example request body |
| `POST /predict` | Score an input with a unique `customer_id` and all 19 fields in `features` |
| `GET /predictions/{snapshot_id}` | Retrieve a saved score. Pass `model_version` to look up a specific version. |
| `GET /summary` | Read batch status and model-quality metrics for monitoring |

## Verify the local stack

After notebook 04 finishes, inspect the running services and the worker and monitor logs from the project directory.

```sh
docker compose ps -a
docker compose logs --tail 20 worker monitor
```

The one-time `migrate` service should show `Exited (0)` after applying the schema. A successful worker run with `rows_scored=0` means there were no new rows to score for the deployed model. The Streamlit **Predict next customer** button can still submit a new synthetic customer and score it immediately.

To verify an online prediction, copy its customer ID from Streamlit, look it up through `GET /predictions/{snapshot_id}` in the FastAPI docs, and match the returned `prediction_id` to the metadata in MLflow's **Practice 7 - online predictions** experiment under **Traces**. Notebook 04 checks the PostgreSQL row and the trace automatically.

In the verified local run, notebook 02 selected XGBoost on validation. Its separate holdout had a ROC-AUC of **0.7767** and a Brier score of **0.1353**. After two synthetic predictions, monitoring showed **6,002 scored records** while quality evaluation still used the **6,000 labeled holdout records**.

## Monitoring

- The **worker** runs every five minutes. It records duration, committed row count, success or failure, and model version in PostgreSQL and MLflow. The prediction key is the input ID plus the model artifact hash, so repeating a run leaves existing predictions intact.
- The **quality monitor** runs every five minutes. It matches predictions from the deployed artifact to observed defaults, measures label coverage, and calculates ROC-AUC when both classes are present, Brier score, and review-queue metrics. It logs a new snapshot when the matched evaluation data or coverage changes.
- The **Monitoring** tab queries FastAPI every 30 seconds. Its scored total includes instant and batch predictions. Batch history counts rows scored by the worker. The held-out quality metrics exclude synthetic examples. Use MLflow to compare training candidates and inspect tracking runs by artifact version.

The holdout outcomes file simulates labels arriving later. To exercise that behavior, begin with a subset of `data/holdout_outcomes.csv`, then make more outcomes available for a later cycle. The scoring worker reads features from PostgreSQL and has no mount for the outcomes CSV.

For an immediate scheduled-service check, run one worker or monitor cycle manually.

```sh
docker compose run --rm worker python batch_predict.py
docker compose run --rm monitor python monitor.py
```

Generated datasets and models are excluded by `.gitignore`. Running the notebooks reproduces them. `docker compose down` stops the services and preserves their data volumes. Use the project files as the root of the repository for submission.
