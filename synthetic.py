"""Repeatable, feature-only examples for the Streamlit demo."""

from random import Random


FIRST_ID = 1_000_000
CUSTOMER_COUNT = 100
END_ID = FIRST_ID + CUSTOMER_COUNT


def synthetic_customer(customer_id):
    random = Random(customer_id)
    credit_limit = random.randrange(3, 101) * 5_000
    missed_payments = random.choice([0, 0, 0, 0, 1, 2, 3])
    balance = credit_limit * random.uniform(0.03, 0.94)
    features = {"LIMIT_BAL": credit_limit}

    for month, status_column in enumerate(("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"), 1):
        if month <= missed_payments:
            status = max(1, missed_payments - month + 1)
            payment = random.choice([0, 0, 100, 300])
        else:
            status = random.choice([-1, 0, 0, 0])
            payment = round(balance) if status == -1 else round(balance * random.uniform(0.04, 0.25))
        features[status_column] = status
        features[f"BILL_AMT{month}"] = round(balance)
        features[f"PAY_AMT{month}"] = payment
        balance = min(credit_limit, max(0, (balance + payment) * random.uniform(0.65, 1.10)))

    return {"customer_id": customer_id, "features": features}
