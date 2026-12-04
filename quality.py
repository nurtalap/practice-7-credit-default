"""Evaluation shared by the training notebook and the label monitor."""

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def evaluate(ids, labels, probabilities, review_fraction=0.10):
    ranked = pd.DataFrame({
        "id": list(ids), "label": list(labels), "probability": list(probabilities),
    })
    ranked = ranked.sort_values(["probability", "id"], ascending=[False, True])
    reviewed = max(1, int(len(ranked) * review_fraction))
    captured = int(ranked.head(reviewed)["label"].sum())
    defaults = int(ranked["label"].sum())
    metrics = {
        "labeled_rows": len(ranked),
        "brier_score": float(brier_score_loss(ranked["label"], ranked["probability"], labels=[0, 1])),
        "reviewed": reviewed,
        "defaults_captured": captured,
        "precision_at_10pct": captured / reviewed,
    }
    if defaults:
        metrics["recall_at_10pct"] = captured / defaults
    if 0 < defaults < len(ranked):
        metrics["roc_auc"] = float(roc_auc_score(ranked["label"], ranked["probability"]))
        metrics["average_precision"] = float(average_precision_score(
            ranked["label"], ranked["probability"]
        ))
    return metrics


def payment_delay_capture(frame, target, reviewed):
    ranked = frame.sort_values(["PAY_0", "ID"], ascending=[False, True])
    return int(ranked.head(reviewed)[target].sum())
