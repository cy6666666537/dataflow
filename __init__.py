"""DataFlow - End-to-End Data Analysis Framework.

A comprehensive Python framework covering the complete data analysis workflow:
  1. Data Collection     - APIs, web scraping, file reading
  2. Data Cleaning       - Missing values, outliers, duplicates
  3. Data Exploration    - Summary stats, correlations
  4. Feature Engineering  - Encoding, scaling, selection
  5. Statistical Analysis - Descriptive, hypothesis, regression
  6. Machine Learning    - Classification, regression, clustering
  7. Visualization       - Plots, heatmaps, dashboards
  8. Reporting           - HTML/PDF reports
"""

__version__ = "0.1.0"
__author__ = "DataFlow Contributors"

from dataflow.pipeline import DataPipeline

__all__ = ["DataPipeline"]
