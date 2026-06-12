"""Machine Learning Clusterer."""

import pandas as pd
import numpy as np
import logging
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


class Clusterer:
    """Clustering model wrapper."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.select_dtypes(include=["number"])
        self.model = None
        self.results = {}

    def kmeans(self, n_clusters: int = 5, random_state: int = 42) -> dict:
        """Perform K-Means clustering."""
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(self.df)
        score = silhouette_score(self.df, labels) if n_clusters > 1 else 0
        results = {
            "n_clusters": n_clusters,
            "silhouette_score": round(float(score), 4),
            "labels": labels.tolist(),
        }
        self.model = model
        self.results = results
        return results

    def dbscan(self, eps: float = 0.5, min_samples: int = 5) -> dict:
        """Perform DBSCAN clustering."""
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(self.df)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        results = {
            "n_clusters": n_clusters,
            "n_noise": list(labels).count(-1),
            "labels": labels.tolist(),
        }
        self.model = model
        self.results = results
        return results

    def hierarchical(self, n_clusters: int = 5) -> dict:
        """Perform Hierarchical clustering."""
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(self.df)
        score = silhouette_score(self.df, labels) if n_clusters > 1 else 0
        results = {
            "n_clusters": n_clusters,
            "silhouette_score": round(float(score), 4),
            "labels": labels.tolist(),
        }
        self.model = model
        self.results = results
        return results
