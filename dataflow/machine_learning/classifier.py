"""Machine Learning Classifier."""

import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

logger = logging.getLogger(__name__)


class Classifier:
    """Classification model wrapper."""

    def __init__(self, df: pd.DataFrame, target_col: str):
        self.df = df
        self.target_col = target_col
        self.model = None
        self.results = {}

    def train_random_forest(self, n_estimators: int = 100, random_state: int = 42) -> dict:
        """Train Random Forest classifier."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "report": classification_report(y, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        }
        self.model = model
        self.results = results
        return results

    def train_svm(self, kernel: str = "rbf", C: float = 1.0) -> dict:
        """Train SVM classifier."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = SVC(kernel=kernel, C=C)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "report": classification_report(y, y_pred, output_dict=True),
        }
        self.model = model
        self.results = results
        return results

    def train_knn(self, n_neighbors: int = 5) -> dict:
        """Train KNN classifier."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "report": classification_report(y, y_pred, output_dict=True),
        }
        self.model = model
        self.results = results
        return results
