"""Policy-oriented trend and compliance indicators."""
import numpy as np
import pandas as pd
from scipy import stats


def theil_sen_trend(series: pd.Series):
    """Robust slope (units / period) with 95 % CI and Mann-Kendall-style p-value (Kendall tau)."""
    s = series.dropna()
    x = np.arange(len(s))
    slope, intercept, lo, hi = stats.theilslopes(s.to_numpy(), x)
    tau, p = stats.kendalltau(x, s.to_numpy())
    return {"slope": slope, "ci_low": lo, "ci_high": hi, "tau": tau, "p_value": p}


def routine_flaring_flags(df, min_persistence=0.3, window="90D"):
    """Flag sites that flare on more than ``min_persistence`` of nights over the most
    recent ``window`` — an operational proxy for 'routine' flaring under the World
    Bank Zero Routine Flaring by 2030 initiative and similar regulations."""
    d = df[(df["site_id"] >= 0) & (df["source"] == "flare")]
    end = d["date"].max()
    recent = d[d["date"] > end - pd.Timedelta(window)]
    n = df.loc[df["date"] > end - pd.Timedelta(window), "date"].nunique()
    pers = recent.groupby("site_id")["date"].nunique() / max(n, 1)
    return pers[pers >= min_persistence].sort_values(ascending=False).rename("recent_persistence")
