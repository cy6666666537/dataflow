"""Dashboard Builder - Multi-chart dashboard."""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


class DashboardBuilder:
    """Build multi-chart dashboards."""

    def __init__(self, df: pd.DataFrame, output_dir: str = None):
        self.df = df
        self.output_dir = output_dir

    def build_overview_dashboard(self, title: str = "Data Overview") -> object:
        """Build a comprehensive overview dashboard."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("Please install matplotlib: pip install matplotlib")

        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Distribution of first 3 numeric columns
        num_cols = self.df.select_dtypes(include=["number"]).columns.tolist()[:3]
        if num_cols:
            ax1 = fig.add_subplot(gs[0, :])
            for col in num_cols:
                self.df[col].dropna().hist(ax=ax1, bins=30, alpha=0.5, label=col)
            ax1.set_title("Distributions")
            ax1.legend()

        # 2. Correlation heatmap
        if len(num_cols) >= 2:
            try:
                import seaborn as sns
                ax2 = fig.add_subplot(gs[1, :2])
                corr = self.df[num_cols].corr()
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax2, square=True)
                ax2.set_title("Correlations")
            except ImportError:
                pass

        # 3. Bar chart of first categorical column vs first numeric
        cat_cols = self.df.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols and num_cols:
            ax3 = fig.add_subplot(gs[1, 2])
            self.df.groupby(cat_cols[0])[num_cols[0]].mean().plot(kind="bar", ax=ax3)
            ax3.set_title(f"{num_cols[0]} by {cat_cols[0]}")
            ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha="right")

        # 4. Shape info
        ax4 = fig.add_subplot(gs[2, :2])
        ax4.axis("off")
        info_text = f"Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns\n"
        info_text += f"Missing: {self.df.isnull().sum().sum()} values\n"
        info_text += f"Columns: {', '.join(self.df.columns.tolist())}"
        ax4.text(0.1, 0.5, info_text, fontsize=12, family="monospace")

        # 5. Summary stats
        ax5 = fig.add_subplot(gs[2, 2])
        ax5.axis("off")
        if num_cols:
            stats_text = ""
            for col in num_cols[:5]:
                stats_text += f"{col}: mean={self.df[col].mean():.2f}, std={self.df[col].std():.2f}\n"
            ax5.text(0.1, 0.5, stats_text, fontsize=10, family="monospace")

        fig.suptitle(title, fontsize=16)
        plt.savefig(f"{self.output_dir}/dashboard.png") if self.output_dir else None
        return fig
