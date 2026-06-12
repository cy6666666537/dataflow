"""Hypothesis Testing Module."""

import pandas as pd
import numpy as np
import logging
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


class HypothesisTest:
    """Perform common statistical hypothesis tests."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def t_test_ind(self, group1_col: str, group2_col: str, value_col: str) -> dict:
        """Independent two-sample t-test."""
        g1 = self.df.loc[self.df[group1_col] == True, value_col].dropna()
        g2 = self.df.loc[self.df[group2_col] == True, value_col].dropna()
        t_stat, p_val = scipy_stats.ttest_ind(g1, g2)
        return {"t_statistic": round(t_stat, 4), "p_value": round(p_val, 4), "significant": bool(p_val < 0.05)}

    def t_test_one(self, value_col: str, hypothesized_mean: float = 0) -> dict:
        """One-sample t-test."""
        data = self.df[value_col].dropna()
        t_stat, p_val = scipy_stats.ttest_1samp(data, hypothesized_mean)
        return {"t_statistic": round(t_stat, 4), "p_value": round(p_val, 4), "significant": bool(p_val < 0.05)}

    def chi_square(self, col1: str, col2: str) -> dict:
        """Chi-square test of independence."""
        contingency = pd.crosstab(self.df[col1], self.df[col2])
        chi2, p_val, dof, expected = scipy_stats.chi2_contingency(contingency)
        return {"chi2_statistic": round(chi2, 4), "p_value": round(p_val, 4), "degrees_of_freedom": dof, "significant": bool(p_val < 0.05)}

    def anova(self, group_col: str, value_col: str) -> dict:
        """One-way ANOVA test."""
        groups = [g[value_col].dropna().values for _, g in self.df.groupby(group_col)]
        f_stat, p_val = scipy_stats.f_oneway(*groups)
        return {"f_statistic": round(f_stat, 4), "p_value": round(p_val, 4), "significant": bool(p_val < 0.05)}

    def mann_whitney(self, group1_col: str, group2_col: str, value_col: str) -> dict:
        """Mann-Whitney U test (non-parametric)."""
        g1 = self.df.loc[self.df[group1_col] == True, value_col].dropna()
        g2 = self.df.loc[self.df[group2_col] == True, value_col].dropna()
        u_stat, p_val = scipy_stats.mannwhitneyu(g1, g2, alternative="two-sided")
        return {"u_statistic": round(u_stat, 4), "p_value": round(p_val, 4), "significant": bool(p_val < 0.05)}

    def normality_test(self, column: str) -> dict:
        """Shapiro-Wilk normality test."""
        data = self.df[column].dropna().values
        if len(data) > 5000:
            data = np.random.choice(data, 5000, replace=False)
        w_stat, p_val = scipy_stats.shapiro(data)
        return {"shapiro_w": round(w_stat, 4), "p_value": round(p_val, 4), "normal": bool(p_val >= 0.05)}
