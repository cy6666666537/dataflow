"""PDF Report Generator."""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


class PDFReporter:
    """Generate PDF reports (via HTML conversion)."""

    def __init__(self, df: pd.DataFrame, title: str = "Data Analysis Report"):
        self.df = df
        self.title = title

    def generate_html(self) -> str:
        """Generate HTML content for PDF conversion."""
        from datetime import datetime
        parts = [
            f"<!DOCTYPE html><html><head><title>{self.title}</title>",
            f"<style>body{{font-family:Arial;margin:20px}}h1{{color:#2c3e50}}</style>",
            f"</head><body><h1>{self.title}</h1>",
            f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
            f"<table border=1><tr>" + "".join(f"<th>{c}</th>" for c in self.df.columns) + "</tr>",
        ]
        for _, row in self.df.head(20).iterrows():
            parts.append("<tr>" + "".join(f"<td>{v}</td>" for v in row.values) + "</tr>")
        parts.append("</table></body></html>")
        return "\n".join(parts)

    def save(self, filepath: str, use_weasyprint: bool = False):
        """Save PDF report.
        
        Args:
            filepath: output PDF path
            use_weasyprint: if True, use WeasyPrint for conversion
        """
        if use_weasyprint:
            try:
                from weasyprint import HTML
                html_content = self.generate_html()
                HTML(string=html_content).write_pdf(filepath)
            except ImportError:
                raise ImportError("Please install weasyprint: pip install weasyprint")
        else:
            # Save as HTML (can be converted to PDF manually)
            html_path = filepath.rsplit(".", 1)[0] + ".html"
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(self.generate_html())
            logger.info(f"HTML report saved to {html_path} (rename to PDF)")
