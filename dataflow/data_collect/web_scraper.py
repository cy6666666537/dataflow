"""Web Scraper for HTML data collection."""

import pandas as pd
import logging
from .collector import DataCollector

logger = logging.getLogger(__name__)


class WebScraper(DataCollector):
    """Scrape data from web pages."""

    def __init__(self, url: str, parser: str = "html.parser", **kwargs):
        super().__init__(source=url, **kwargs)
        self.url = url
        self.parser = parser

    def collect(self) -> pd.DataFrame:
        """Scrape web page and return tabular data."""
        try:
            import requests
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("Please install requests and beautifulsoup4: pip install requests beautifulsoup4")

        logger.info(f"Scraping web page: {self.url}")
        
        response = requests.get(self.url)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, self.parser)
        
        tables = soup.find_all("table")
        if tables:
            dataframes = []
            for table in tables:
                rows = table.find_all("tr")
                if rows:
                    header = [th.get_text(strip=True) for th in rows[0].find_all(["th", "td"])]
                    data = []
                    for row in rows[1:]:
                        cells = [td.get_text(strip=True) for td in row.find_all("td")]
                        if cells:
                            data.append(cells)
                    df = pd.DataFrame(data, columns=header if header else None)
                    dataframes.append(df)
            if dataframes:
                return pd.concat(dataframes, ignore_index=True)
        
        text = soup.get_text(separator="\n", strip=True)
        return pd.DataFrame({"content": [text]})

    def scrape_by_selector(self, selector: str) -> pd.DataFrame:
        """Scrape elements by CSS selector."""
        try:
            from bs4 import BeautifulSoup
            import requests
        except ImportError:
            raise ImportError("Please install requests and beautifulsoup4")
        
        response = requests.get(self.url)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, self.parser)
        elements = soup.select(selector)
        
        data = [{"text": el.get_text(strip=True), "html": str(el)[:200]} for el in elements]
        return pd.DataFrame(data)
