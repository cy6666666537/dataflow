"""Model Evaluator."""

import pandas as pd
import numpy as np
import logging
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score, roc_auc_score,
    confusion_matrix, classification_report
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate machine learning models."""

    def __init__(self, y_true, y_pred, y_proba=None, task="classification"):
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_proba = y_proba
        self.task = task
        self.results = {}

    def evaluate_classification(self) -> dict:
        """Evaluate classification model."""
        results = {
            "accuracy": round(float(accuracy_score(self.y_true, self.y_pred)), 4),
            "precision": round(float(precision_score(self.y_true, self.y_pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(self.y_true, self.y_pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(self.y_true, self.y_pred, average="weighted", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(self.y_true, self.y_pred).tolist(),
            "report": classification_report(self.y_true, self.y_pred, output_dict=True),
        }
        if self.y_proba is not None:
            try:
                results["roc_auc"] = round(float(roc_auc_score(self.y_true, self.y_proba[:, 1])), 4)
            except Exception:
                results["roc_auc"] = None
        self.results = results
        return results

    def evaluate_regression(self) -> dict:
        """Evaluate regression model."""
        results = {
            "mse": round(float(mean_squared_error(self.y_true, self.y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(self.y_true, self.y_pred))), 4),
            "mae": round(float(mean_absolute_error(self.y_true, self.y_pred)), 4),
            "r2": round(float(r2_score(self.y_true, self.y_pred)), 4),
        }
        self.results = results
        return results

    def get_full_report(self) -> dict:
        """Get full evaluation report."""
        if self.task == "classification":
            return self.evaluate_classification()
        return self.evaluate_regression()
