from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_tools import load_data


@dataclass(frozen=True)
class LSPortfolioConfig:
    signal_col: str
    ret_col: str = "RET"
    weight_col: str = "ME"
    long_quantile: float = 0.3
    short_quantile: float = 0.3
    long_side: str = "high"  # "high" or "low"
    weight: str = "value"  # "value" or "equal"


def _weighted_mean(values: pd.Series, weights: pd.Series | None) -> float:
    if weights is None:
        return float(values.mean()) if len(values) else np.nan
    if weights.sum() == 0:
        return np.nan
    return float(np.average(values, weights=weights))


def build_ls_portfolio(df: pd.DataFrame, config: LSPortfolioConfig) -> pd.DataFrame:
    """Construct a monthly long-short portfolio based on a signal."""
    out_rows = []

    if "mdate_dt" not in df.columns:
        df = df.copy()
        df["mdate_dt"] = pd.to_datetime(df["mdate"].astype(str), format="%Y%m", errors="coerce")

    for mdate, g in df.groupby("mdate_dt"):
        g = g.dropna(subset=[config.signal_col, config.ret_col])
        if g.empty:
            continue

        if config.weight == "value":
            g = g.dropna(subset=[config.weight_col])
            weights = g[config.weight_col]
        else:
            weights = None

        if g.empty:
            continue

        if config.long_side == "high":
            long_cut = g[config.signal_col].quantile(1 - config.long_quantile)
            short_cut = g[config.signal_col].quantile(config.short_quantile)
            long = g[g[config.signal_col] >= long_cut]
            short = g[g[config.signal_col] <= short_cut]
        else:
            long_cut = g[config.signal_col].quantile(config.long_quantile)
            short_cut = g[config.signal_col].quantile(1 - config.short_quantile)
            long = g[g[config.signal_col] <= long_cut]
            short = g[g[config.signal_col] >= short_cut]

        if long.empty or short.empty:
            continue

        long_ret = _weighted_mean(long[config.ret_col], long[config.weight_col] if weights is not None else None)
        short_ret = _weighted_mean(short[config.ret_col], short[config.weight_col] if weights is not None else None)
        ls_ret = long_ret - short_ret

        out_rows.append(
            {
                "mdate_dt": mdate,
                "long_ret": long_ret,
                "short_ret": short_ret,
                "ls_ret": ls_ret,
                "n_long": int(len(long)),
                "n_short": int(len(short)),
            }
        )

    return pd.DataFrame(out_rows).sort_values("mdate_dt").reset_index(drop=True)


def performance_summary(returns: pd.Series, periods_per_year: int = 12) -> dict:
    returns = returns.dropna()
    if returns.empty:
        return {}
    mean = returns.mean()
    std = returns.std(ddof=1)
    sharpe = (mean / std) * np.sqrt(periods_per_year) if std != 0 else np.nan
    return {
        "mean": float(mean),
        "std": float(std),
        "sharpe": float(sharpe),
        "min": float(returns.min()),
        "max": float(returns.max()),
    }


def example_run() -> None:
    df = load_data()
    cfg = LSPortfolioConfig(signal_col="ivol", long_side="low", weight="value")
    ls = build_ls_portfolio(df, cfg)
    stats = performance_summary(ls["ls_ret"])
    print(stats)


if __name__ == "__main__":
    example_run()
