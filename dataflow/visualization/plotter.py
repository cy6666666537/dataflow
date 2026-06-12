"""Plotter - Unified visualization tool."""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Plotter:
    """Generate common plots for data analysis."""

    def __init__(self, df: pd.DataFrame, output_dir: str = None):
        self.df = df
        self.output_dir = output_dir
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
            self.plt = plt
            self.sns = sns
        except ImportError:
            raise ImportError("Please install matplotlib and seaborn: pip install matplotlib seaborn")

    def distribution_plot(self, columns: list = None, save: bool = False) -> object:
        """Generate distribution plots for numeric columns."""
        if columns is None:
            columns = self.df.select_dtypes(include=["number"]).columns.tolist()
        fig, axes = self.plt.subplots(len(columns), 1, figsize=(10, 3 * len(columns)))
        if len(columns) == 1:
            axes = [axes]
        for ax, col in zip(axes, columns):
            if col in self.df.columns:
                self.df[col].dropna().hist(bins=30, ax=ax)
                ax.set_title(f"Distribution of {col}")
                ax.set_xlabel(col)
        self.plt.tight_layout()
        if save:
            filepath = f"{self.output_dir}/distribution.png" if self.output_dir else "distribution.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig

    def correlation_heatmap(self, method: str = "pearson", save: bool = False) -> object:
        """Generate correlation heatmap."""
        numeric_df = self.df.select_dtypes(include=["number"])
        corr = numeric_df.corr(method=method)
        fig, ax = self.plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, square=True)
        ax.set_title("Correlation Heatmap")
        if save:
            filepath = f"{self.output_dir}/correlation_heatmap.png" if self.output_dir else "correlation_heatmap.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig

    def boxplot(self, column: str = None, by: str = None, save: bool = False) -> object:
        """Generate boxplot."""
        fig, ax = self.plt.subplots(figsize=(10, 6))
        if by:
            if by in self.df.columns and column in self.df.columns:
                self.df.boxplot(column=column, by=by, ax=ax)
            else:
                self.df.boxplot(ax=ax)
        else:
            numeric_cols = self.df.select_dtypes(include=["number"]).columns.tolist()
            if numeric_cols:
                self.df[numeric_cols].boxplot(ax=ax)
        ax.set_title("Boxplot")
        self.plt.tight_layout()
        if save:
            filepath = f"{self.output_dir}/boxplot.png" if self.output_dir else "boxplot.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig

    def scatter_matrix(self, columns: list = None, save: bool = False) -> object:
        """Generate scatter matrix."""
        from pandas.plotting import scatter_matrix as sm
        if columns is None:
            columns = self.df.select_dtypes(include=["number"]).columns.tolist()[:10]
        fig = sm(self.df[columns], figsize=(12, 12), diagonal="hist")
        self.plt.suptitle("Scatter Matrix")
        if save:
            filepath = f"{self.output_dir}/scatter_matrix.png" if self.output_dir else "scatter_matrix.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig

    def bar_chart(self, x: str, y: str, title: str = None, save: bool = False) -> object:
        """Generate bar chart."""
        fig, ax = self.plt.subplots(figsize=(10, 6))
        if x in self.df.columns and y in self.df.columns:
            self.df.groupby(x)[y].mean().plot(kind="bar", ax=ax)
        ax.set_title(title or f"{y} by {x}")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        self.plt.xticks(rotation=45)
        self.plt.tight_layout()
        if save:
            filepath = f"{self.output_dir}/bar_chart.png" if self.output_dir else "bar_chart.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig

    def line_chart(self, x: str = None, y: str = None, title: str = None, save: bool = False) -> object:
        """Generate line chart."""
        fig, ax = self.plt.subplots(figsize=(12, 6))
        if x and y and x in self.df.columns and y in self.df.columns:
            self.df.set_index(x)[y].plot(ax=ax)
        else:
            numeric_cols = self.df.select_dtypes(include=["number"]).columns.tolist()
            if numeric_cols:
                self.df[numeric_cols].plot(ax=ax)
        ax.set_title(title or "Line Chart")
        self.plt.tight_layout()
        if save:
            filepath = f"{self.output_dir}/line_chart.png" if self.output_dir else "line_chart.png"
            self.plt.savefig(filepath)
            self.plt.close()
        return fig
