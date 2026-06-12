"""Data Collector Base Class."""

from abc import ABC, abstractmethod
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class DataCollector(ABC):
    """Abstract base class for all data collectors."""

    def __init__(self, source: str, **kwargs):
        self.source = source
        self.kwargs = kwargs
        self._data = None

    @abstractmethod
    def collect(self) -> pd.DataFrame:
        """Collect data from the source."""
        pass

    def get_data(self) -> pd.DataFrame:
        """Return collected data."""
        if self._data is None:
            self._data = self.collect()
            logger.info(f"Collected {len(self._data)} rows from {self.source}")
        return self._data

    def clear_cache(self):
        """Clear cached data."""
        self._data = None
