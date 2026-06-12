"""Machine Learning Regressor."""

import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


class Regressor:
    """Regression model wrapper."""

    def __init__(self, df: pd.DataFrame, target_col: str):
        self.df = df
        self.target_col = target_col
        self.model = None
        self.results = {}

    def train_random_forest(self, n_estimators: int = 100, random_state: int = 42) -> dict:
        """Train Random Forest regressor."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "r2_score": round(float(r2_score(y, y_pred)), 4),
            "mse": round(float(mean_squared_error(y, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y, y_pred)), 4),
        }
        self.model = model
        self.results = results
        return results

    def train_ridge(self, alpha: float = 1.0) -> dict:
        """Train Ridge regression."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = Ridge(alpha=alpha)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "r2_score": round(float(r2_score(y, y_pred)), 4),
            "mse": round(float(mean_squared_error(y, y_pred)), 4),
            "coefficients": {col: round(float(c), 4) for col, c in zip(X.columns, model.coef_)},
            "intercept": round(float(model.intercept_), 4),
        }
        self.model = model
        self.results = results
        return results

    def train_svr(self, kernel: str = "rbf", C: float = 1.0) -> dict:
        """Train SVR model."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        model = SVR(kernel=kernel, C=C)
        model.fit(X, y)
        y_pred = model.predict(X)
        results = {
            "r2_score": round(float(r2_score(y, y_pred)), 4),
            "mse": round(float(mean_squared_error(y, y_pred)), 4),
        }
        self.model = model
        self.results = results
        return results
