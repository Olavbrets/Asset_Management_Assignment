#%%
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import quantstats as qs

from data_tools import load_data
from ls_portfolio import LSPortfolioConfig, build_ls_portfolio, performance_summary


try:
    import ipywidgets as widgets
    from IPython.display import display
except ImportError as exc:  # pragma: no cover
    raise ImportError("ipywidgets is required for interactive plots") from exc


df = load_data()

signal_widget = widgets.Dropdown(
    options=["RET11", "ME", "b", "h", "s", "ivol", "BEME", "OP", "INV"],
    value="ivol",
    description="Signal",
)

long_side_widget = widgets.Dropdown(
    options=["high", "low"],
    value="low",
    description="Long side",
)

weight_widget = widgets.Dropdown(
    options=["value", "equal"],
    value="value",
    description="Weight",
)

long_q_widget = widgets.FloatSlider(
    value=0.3,
    min=0.1,
    max=0.5,
    step=0.05,
    description="Long q",
    readout_format=".2f",
)

short_q_widget = widgets.FloatSlider(
    value=0.3,
    min=0.1,
    max=0.5,
    step=0.05,
    description="Short q",
    readout_format=".2f",
)


def run_portfolio(signal_col, long_side, weight, long_q, short_q):
    cfg = LSPortfolioConfig(
        signal_col=signal_col,
        long_side=long_side,
        weight=weight,
        long_quantile=long_q,
        short_quantile=short_q,
    )
    ls = build_ls_portfolio(df, cfg)

    plt.figure(figsize=(10, 4))
    plt.plot(ls["mdate_dt"], ls["ls_ret"], label="L/S return")
    plt.title("Long-Short Portfolio Returns")
    plt.xlabel("Date")
    plt.ylabel("Monthly return")
    plt.tight_layout()
    plt.show()

    stats = performance_summary(ls["ls_ret"])
    display(pd.DataFrame([stats]))

    # QuantStats report using excess returns and market benchmark
    merged = ls.merge(
        df[["mdate_dt", "RF", "MktRF"]].drop_duplicates(subset=["mdate_dt"]),
        on="mdate_dt",
        how="inner",
    ).set_index("mdate_dt")
    excess = merged["ls_ret"] - merged["RF"]
    benchmark = merged["MktRF"]
    qs.reports.full(
        excess,
        benchmark=benchmark,
        periods_per_year=12,
        title="L/S Excess Return Report",
        output=None,
    )


ui = widgets.VBox(
    [
        signal_widget,
        long_side_widget,
        weight_widget,
        long_q_widget,
        short_q_widget,
    ]
)

out = widgets.interactive_output(
    run_portfolio,
    {
        "signal_col": signal_widget,
        "long_side": long_side_widget,
        "weight": weight_widget,
        "long_q": long_q_widget,
        "short_q": short_q_widget,
    },
)

display(ui, out)
