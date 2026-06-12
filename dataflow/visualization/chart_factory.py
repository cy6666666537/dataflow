"""Chart Factory - Pre-built chart templates."""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ChartFactory:
    """Factory for creating common chart types."""

    @staticmethod
    def create_bar_chart(df: pd.DataFrame, x: str, y: str, title: str = None, output_dir: str = None):
        """Create a bar chart and save it."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("Please install matplotlib: pip install matplotlib")
        fig, ax = plt.subplots(figsize=(10, 6))
        df.groupby(x)[y].mean().plot(kind="bar", ax=ax)
        ax.set_title(title or f"{y} by {x}")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        plt.xticks(rotation=45)
        plt.tight_layout()
        if output_dir:
            filepath = f"{output_dir}/bar_chart.png"
            plt.savefig(filepath)
        return fig

    @staticmethod
    def create_heatmap(df: pd.DataFrame, title: str = None, output_dir: str = None):
        """Create a heatmap."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            raise ImportError("Please install seaborn: pip install seaborn")
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.select_dtypes(include=["number"]).corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, square=True)
        ax.set_title(title or "Correlation Heatmap")
        if output_dir:
            filepath = f"{output_dir}/heatmap.png"
            plt.savefig(filepath)
        return fig
