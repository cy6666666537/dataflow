"""HTML Report Generator."""

import pandas as pd
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class HTMLReporter:
    """Generate HTML-formatted reports."""

    def __init__(self, df: pd.DataFrame, title: str = "Data Analysis Report"):
        self.df = df
        self.title = title

    def generate(self) -> str:
        """Generate HTML report string."""
        html_parts = [
            f"<!DOCTYPE html>",
            f"<html><head><title>{self.title}</title>",
            f"<style>",
            f"body {{ font-family: Arial, sans-serif; margin: 20px; }}",
            f"h1 {{ color: #2c3e50; }}",
            f"h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 5px; }}",
            f"table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}",
            f"th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}",
            f"th {{ background-color: #3498db; color: white; }}",
            f"tr:nth-child(even) {{ background-color: #f2f2f2; }}",
            f".summary {{ background: #ecf0f1; padding: 15px; border-radius: 5px; margin: 10px 0; }}",
            f"</style></head><body>",
            f"<h1>{self.title}</h1>",
            f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
        ]

        # Dataset overview
        html_parts.append('<div class="summary">')
        html_parts.append(f"<h2>Dataset Overview</h2>")
        html_parts.append(f"<p><strong>Rows:</strong> {self.df.shape[0]}</p>")
        html_parts.append(f"<p><strong>Columns:</strong> {self.df.shape[1]}</p>")
        html_parts.append(f"<p><strong>Missing Values:</strong> {int(self.df.isnull().sum().sum())}</p>")
        html_parts.append(f"<p><strong>Duplicate Rows:</strong> {int(self.df.duplicated().sum())}</p>")
        html_parts.append("</div>")

        # Data types
        html_parts.append("<h2>Data Types</h2>")
        dt_df = pd.DataFrame({
            "Type": [str(t) for t in self.df.dtypes],
            "Missing": [int(self.df[c].isnull().sum()) for c in self.df.columns],
            "Non-Null": [int(self.df[c].notnull().sum()) for c in self.df.columns],
        })
        html_parts.append(dt_df.to_html(index=False))

        # Numeric summary
        num_cols = self.df.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            html_parts.append("<h2>Numeric Summary</h2>")
            html_parts.append(self.df[num_cols].describe().to_html())

        # Preview
        html_parts.append("<h2>Data Preview</h2>")
        html_parts.append(self.df.head(10).to_html(index=False))

        html_parts.append("</body></html>")
        return "\n".join(html_parts)

    def save(self, filepath: str):
        """Save HTML report to file."""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.generate())
        logger.info(f"HTML report saved to {filepath}")
