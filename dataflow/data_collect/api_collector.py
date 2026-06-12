"""API Data Collector."""

import requests
import pandas as pd
import logging
from .collector import DataCollector

logger = logging.getLogger(__name__)


class APICollector(DataCollector):
    """Collect data from REST APIs."""

    def __init__(self, url: str, method: str = "GET", headers: dict = None, 
                 params: dict = None, data: dict = None, **kwargs):
        super().__init__(source=url, **kwargs)
        self.url = url
        self.method = method.upper()
        self.headers = headers or {}
        self.params = params or {}
        self.data = data or {}

    def collect(self) -> pd.DataFrame:
        """Fetch data from API and return as DataFrame."""
        logger.info(f"Collecting data from API: {self.url}")
        
        response = requests.request(
            method=self.method,
            url=self.url,
            headers=self.headers,
            params=self.params,
            json=self.data if self.method == "POST" else None
        )
        response.raise_for_status()
        
        data = response.json()
        
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            list_data = None
            for key, value in data.items():
                if isinstance(value, list) and len(value) > 0:
                    list_data = value
                    break
            if list_data is not None:
                df = pd.DataFrame(list_data)
            else:
                df = pd.DataFrame([data])
        else:
            df = pd.DataFrame([{"raw": str(data)}])
        
        return df

    def collect_paginated(self, page_param: str = "page", page_size: int = 100, 
                          max_pages: int = 100) -> pd.DataFrame:
        """Collect data with pagination support."""
        all_data = []
        page = 1
        
        while page <= max_pages:
            self.params[page_param] = page
            df = self.get_data()
            all_data.append(df)
            
            if len(df) < page_size:
                break
            page += 1
            self.clear_cache()
        
        return pd.concat(all_data, ignore_index=True)
