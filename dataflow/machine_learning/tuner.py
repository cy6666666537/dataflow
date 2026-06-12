"""Hyperparameter Tuner."""

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import GridSearchCV, cross_val_score

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """Tune hyperparameters using grid search."""

    def __init__(self, model, param_grid: dict, cv: int = 5, scoring: str = None):
        self.model = model
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.grid_search = None
        self.best_params = None
        self.best_score = None

    def fit(self, X, y) -> dict:
        """Run grid search."""
        self.grid_search = GridSearchCV(
            self.model, self.param_grid, cv=self.cv,
            scoring=self.scoring, n_jobs=-1, return_train_score=True
        )
        self.grid_search.fit(X, y)
        self.best_params = self.grid_search.best_params_
        self.best_score = round(float(self.grid_search.best_score_), 4)

        results = {
            "best_params": self.best_params,
            "best_cv_score": self.best_score,
            "all_results": {
                "params": str(self.grid_search.cv_results_["params"]),
                "mean_test_score": [round(float(s), 4) for s in self.grid_search.cv_results_["mean_test_score"]],
            },
        }
        return results

    def get_rankings(self, top_n: int = 10) -> pd.DataFrame:
        """Get parameter rankings."""
        if self.grid_search is None:
            raise ValueError("Call fit() first")
        results = self.grid_search.cv_results_
        df = pd.DataFrame({
            "params": results["params"],
            "mean_score": results["mean_test_score"],
            "std_score": results["std_test_score"],
        })
        return df.nlargest(top_n, "mean_score")
