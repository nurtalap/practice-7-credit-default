CREATE TABLE IF NOT EXISTS input_data (
    id bigint PRIMARY KEY,
    limit_bal integer NOT NULL,
    pay_0 integer NOT NULL,
    pay_2 integer NOT NULL,
    pay_3 integer NOT NULL,
    pay_4 integer NOT NULL,
    pay_5 integer NOT NULL,
    pay_6 integer NOT NULL,
    bill_amt1 integer NOT NULL,
    bill_amt2 integer NOT NULL,
    bill_amt3 integer NOT NULL,
    bill_amt4 integer NOT NULL,
    bill_amt5 integer NOT NULL,
    bill_amt6 integer NOT NULL,
    pay_amt1 integer NOT NULL,
    pay_amt2 integer NOT NULL,
    pay_amt3 integer NOT NULL,
    pay_amt4 integer NOT NULL,
    pay_amt5 integer NOT NULL,
    pay_amt6 integer NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id bigint NOT NULL REFERENCES input_data(id),
    prediction double precision NOT NULL CHECK (prediction BETWEEN 0 AND 1),
    prediction_timestamp timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    model_version text NOT NULL,
    PRIMARY KEY (id, model_version)
);

CREATE TABLE IF NOT EXISTS batch_runs (
    run_id uuid PRIMARY KEY,
    model_version text,
    started_at timestamptz NOT NULL,
    finished_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    rows_scored integer NOT NULL CHECK (rows_scored >= 0),
    duration_seconds double precision NOT NULL CHECK (duration_seconds >= 0),
    status text NOT NULL CHECK (status IN ('success', 'failed')),
    error_type text
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    model_version text NOT NULL,
    outcomes_hash text NOT NULL,
    evaluated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    metrics jsonb NOT NULL,
    PRIMARY KEY (model_version, outcomes_hash)
);

-- Apply these columns to databases created by the original batch project too.
ALTER TABLE input_data ADD COLUMN IF NOT EXISTS is_synthetic boolean NOT NULL DEFAULT FALSE;
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS decision_threshold double precision
    CHECK (decision_threshold BETWEEN 0 AND 1);
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS prediction_id uuid;
