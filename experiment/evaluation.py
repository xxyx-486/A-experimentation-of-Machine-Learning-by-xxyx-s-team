from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def probability_scores(model, X) -> np.ndarray:
    positive_index = list(model.classes_).index(1)
    return model.predict_proba(X)[:, positive_index]


def classification_metrics(y_true, probabilities, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Precision": float(precision_score(y_true, predicted, zero_division=0)),
        "Recall": float(recall_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, probabilities)),
        "Average_Precision": float(average_precision_score(y_true, probabilities)),
    }


def best_f1_threshold(y_true, probabilities) -> Tuple[float, pd.DataFrame]:
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = []
    for threshold in thresholds:
        predicted = (np.asarray(probabilities) >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "Precision": float(precision_score(y_true, predicted, zero_division=0)),
            "Recall": float(recall_score(y_true, predicted, zero_division=0)),
            "F1": float(f1_score(y_true, predicted, zero_division=0)),
        })
    curve = pd.DataFrame(rows)
    best_index = int(curve["F1"].to_numpy().argmax())
    return float(curve.iloc[best_index]["threshold"]), curve


def confusion_counts(y_true, probabilities, threshold: float = 0.5):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
