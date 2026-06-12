"""Regression Analysis Module."""

import pandas as pd
import numpy as np
import logging
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score

logger = logging.getLogger(__name__)


class RegressionAnalysis:
    """Perform regression analysis."""

    def __init__(self, df: pd.DataFrame, target_col: str):
        self.df = df
        self.target_col = target_col
        self.model = None
        self.results = {}

    def linear_regression(self, feature_cols: list = None) -> dict:
        """Fit linear regression model."""
        if feature_cols is None:
            feature_cols = self.df.select_dtypes(include=["number"]).columns.tolist()
            feature_cols = [c for c in feature_cols if c != self.target_col]
        X = self.df[feature_cols].dropna()
        y = self.df.loc[X.index, self.target_col]
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "r2_score": round(float(r2_score(y, y_pred)), 4),
            "mse": round(float(mean_squared_error(y, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y, y_pred)), 4),
            "coefficients": {col: round(float(coeff), 4) for col, coeff in zip(feature_cols, model.coef_)},
            "intercept": round(float(model.intercept_), 4),
        }
        self.model = model
        self.results = results
        return results

    def logistic_regression(self, feature_cols: list = None, C: float = 1.0) -> dict:
        """Fit logistic regression model."""
        if feature_cols is None:
            feature_cols = self.df.select_dtypes(include=["number"]).columns.tolist()
            feature_cols = [c for c in feature_cols if c != self.target_col]
        X = self.df[feature_cols].dropna()
        y = self.df.loc[X.index, self.target_col]
        model = LogisticRegression(C=C, max_iter=1000)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "coefficients": {col: round(float(coeff), 4) for col, coeff in zip(feature_cols, model.coef_[0])},
            "intercept": round(float(model.intercept_[0]), 4),
        }
        self.model = model
        self.results = results
        return results
