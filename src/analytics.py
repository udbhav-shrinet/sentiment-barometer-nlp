"""
Part 2: Statistical & Cross-Channel Triangulation.
"""

import numpy as np
import pandas as pd
from scipy import stats
from src.config import RANDOM_SEED


def bootstrap_ci(
    arr: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = RANDOM_SEED,
) -> tuple:
    """Computes non-parametric bootstrap confidence interval for the mean."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else np.nan
        return val, val
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    ci_low = float(np.percentile(means, 100 * alpha / 2))
    ci_high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return ci_low, ci_high


def summarize_group(
    df: pd.DataFrame, group_col: str, top_n: int = None
) -> pd.DataFrame:
    """
    Computes statistical sentiment summary across segments:
    - Parametric and non-parametric dispersion: Mean, Median, SD, IQR
    - 95% Bootstrap CI
    - Confidence-Weighted Polarity
    - Unique-Story-Only Polarity (filtering out syndicated wire duplicates)
    """
    records = []
    counts = df[group_col].fillna("Unknown").value_counts()
    keys = counts.index[:top_n] if top_n else counts.index

    for k in keys:
        sub = df[df[group_col].fillna("Unknown") == k]
        pol = sub["Net_Sentiment_Polarity"].values
        wt = sub.get("Sentiment_Score", pd.Series(np.ones(len(sub)))).values
        uniq = sub[sub.get("Is_Unique_Story", True)]["Net_Sentiment_Polarity"].values
        ci_lo, ci_hi = bootstrap_ci(pol)
        conf_wt_pol = np.sum(pol * wt) / np.sum(wt) if np.sum(wt) > 0 else np.nan

        records.append({
            "Dimension": group_col,
            "Segment": str(k),
            "Total_Articles": int(len(sub)),
            "Unique_Stories": int(sub.get("Is_Unique_Story", True).sum()),
            "Mean_Polarity": round(float(np.mean(pol)), 4),
            "Median_Polarity": round(float(np.median(pol)), 4),
            "Std_Dev": round(float(np.std(pol, ddof=1)) if len(pol) > 1 else 0.0, 4),
            "IQR": round(float(np.percentile(pol, 75) - np.percentile(pol, 25)), 4),
            "CI_95_Low": round(ci_lo, 4),
            "CI_95_High": round(ci_hi, 4),
            "Conf_Weighted_Polarity": round(float(conf_wt_pol), 4),
            "Unique_Only_Polarity": round(float(np.mean(uniq)) if len(uniq) > 0 else np.nan, 4),
            "Pct_NEG": round(float((sub["Sentiment_Class"] == "NEG").mean() * 100), 2),
            "Pct_POS": round(float((sub["Sentiment_Class"] == "POS").mean() * 100), 2),
        })
    return pd.DataFrame(records)


def compute_temporal_surges(df: pd.DataFrame, date_col: str = "Date_Parsed") -> pd.DataFrame:
    """
    Computes daily aggregated sentiment time series:
    - 7-day and 30-day rolling polarity averages
    - 30-day rolling volatility
    - Daily negative surge z-score (flagging days with Z > 2.0)
    """
    valid = df.dropna(subset=[date_col]).copy()
    valid["Date_Day"] = valid[date_col].dt.floor("D")

    daily = (
        valid.groupby("Date_Day")
        .agg(
            Article_Count=("Net_Sentiment_Polarity", "count"),
            Mean_Polarity=("Net_Sentiment_Polarity", "mean"),
            Neg_Count=("Sentiment_Class", lambda s: (s == "NEG").sum()),
        )
        .sort_index()
    )

    daily["Rolling_7D_Polarity"] = daily["Mean_Polarity"].rolling("7D", min_periods=1).mean()
    daily["Rolling_30D_Polarity"] = daily["Mean_Polarity"].rolling("30D", min_periods=1).mean()
    daily["Rolling_30D_Volatility"] = daily["Mean_Polarity"].rolling("30D", min_periods=2).std().fillna(0.0)

    neg_mean = daily["Neg_Count"].mean()
    neg_std = daily["Neg_Count"].std(ddof=1)
    daily["Neg_Surge_ZScore"] = (daily["Neg_Count"] - neg_mean) / (neg_std if neg_std > 0 else 1.0)
    daily["Is_Negative_Surge"] = daily["Neg_Surge_ZScore"] > 2.0
    return daily.reset_index()


def triangulate_field_surveys(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> dict:
    """
    Tests statistical significance of pre- vs post-campaign survey shifts
    using Mann-Whitney U test (ordinal sentiment) and Chi-square contingency test.
    """
    pre_col = [c for c in pre_df.columns if "Sentiment" in str(c)][0]
    post_col = [c for c in post_df.columns if "Sentiment" in str(c)][0]

    pre_vals = pre_df[pre_col].dropna().astype(str).str.strip()
    post_vals = post_df[post_col].dropna().astype(str).str.strip()

    ord_map = {
        "Happy": 1.0, "Good": 1.0, "Neutral": 0.0,
        "Lack of Awareness": -0.5, "Unhappy": -1.0, "Bad": -1.0
    }
    pre_num = pre_vals.map(ord_map).dropna()
    post_num = post_vals.map(ord_map).dropna()

    u_stat, u_pval = (
        stats.mannwhitneyu(pre_num, post_num, alternative="two-sided")
        if len(pre_num) > 0 and len(post_num) > 0 else (np.nan, np.nan)
    )

    ct = pd.crosstab(
        pd.Series(["Pre"] * len(pre_vals) + ["Post"] * len(post_vals), name="Phase"),
        pd.Series(list(pre_vals) + list(post_vals), name="Sentiment"),
    )
    chi2_stat, chi2_pval, _, _ = (
        stats.chi2_contingency(ct)
        if ct.shape[0] > 1 and ct.shape[1] > 1 else (np.nan, np.nan, 0, None)
    )

    return {
        "Channel": "Field Surveys (Pre vs Post)",
        "Pre_N": len(pre_vals),
        "Post_N": len(post_vals),
        "Pre_Mean_Ordinal": round(float(pre_num.mean()), 4) if len(pre_num) > 0 else np.nan,
        "Post_Mean_Ordinal": round(float(post_num.mean()), 4) if len(post_num) > 0 else np.nan,
        "Chi2_Stat": round(float(chi2_stat), 4) if not np.isnan(chi2_stat) else np.nan,
        "Chi2_PValue": round(float(chi2_pval), 6) if not np.isnan(chi2_pval) else np.nan,
        "MannWhitney_U": round(float(u_stat), 4) if not np.isnan(u_stat) else np.nan,
        "MannWhitney_PValue": round(float(u_pval), 6) if not np.isnan(u_pval) else np.nan,
        "Significant_at_0.05": bool(chi2_pval < 0.05) if not np.isnan(chi2_pval) else False,
    }
