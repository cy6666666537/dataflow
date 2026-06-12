"""Report Generator."""

import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate analysis reports."""

    def __init__(self, df: pd.DataFrame, title: str = "Data Analysis Report"):
        self.df = df
        self.title = title
        self.sections = []

    def add_section(self, title: str, content: str):
        """Add a section to the report."""
        self.sections.append({"title": title, "content": content})

    def generate_data_summary(self) -> str:
        """Generate data summary section."""
        lines = [
            f"# {self.title}",
            f"",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"",
            f"## Dataset Overview",
            f"",
            f"- **Rows**: {self.df.shape[0]}",
            f"- **Columns**: {self.df.shape[1]}",
            f"- **Missing Values**: {int(self.df.isnull().sum().sum())}",
            f"- **Duplicates**: {int(self.df.duplicated().sum())}",
            f"",
        ]
        self.add_section("Data Summary", "\n".join(lines))
        return self.sections[-1]["content"]

    def generate_statistics(self, numeric_cols: list = None) -> str:
        """Generate statistics section."""
        if numeric_cols is None:
            numeric_cols = self.df.select_dtypes(include=["number"]).columns.tolist()

        lines = ["## Statistical Summary", ""]
        lines.append("| Column | Count | Mean | Std | Min | 25% | 50% | 75% | Max |")
        lines.append("|--------|-------|------|-----|-----|-----|-----|-----|-----|")
        for col in numeric_cols:
            if col in self.df.columns:
                s = self.df[col]
                lines.append(
                    f"| {col} | {int(s.count())} | {s.mean():.4f} | {s.std():.4f} "
                    f"| {s.min():.4f} | {s.quantile(0.25):.4f} | {s.median():.4f} "
                    f"| {s.quantile(0.75):.4f} | {s.max():.4f} |"
                )
        lines.append("")
        self.add_section("Statistics", "\n".join(lines))
        return self.sections[-1]["content"]

    def generate_findings(self, findings: list) -> str:
        """Add custom findings."""
        lines = ["## Key Findings", ""]
        for i, finding in enumerate(findings, 1):
            lines.append(f"{i}. {finding}")
        lines.append("")
        self.add_section("Findings", "\n".join(lines))
        return self.sections[-1]["content"]

    def to_dict(self) -> dict:
        """Convert report to dictionary."""
        return {
            "title": self.title,
            "generated_at": datetime.now().isoformat(),
            "sections": self.sections,
        }

    def save_json(self, filepath: str):
        """Save report as JSON."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Report saved to {filepath}")
