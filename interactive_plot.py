from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _equal_weighted(df: pd.DataFrame, metric: str) -> pd.Series:
    return df.groupby("mdate_dt")[metric].mean()


def _value_weighted_return(df: pd.DataFrame) -> pd.Series:
    df = df.dropna(subset=["RET", "ME"])
    if df.empty:
        return pd.Series(dtype=float)
    df = df.assign(weighted_ret=df["RET"] * df["ME"])
    grouped = df.groupby("mdate_dt").agg(ret_sum=("weighted_ret", "sum"), w_sum=("ME", "sum"))
    return grouped["ret_sum"] / grouped["w_sum"]

def _to_index(series: pd.Series) -> pd.Series:
    series = series.dropna()
    if series.empty:
        return series
    index = (1 + series).cumprod()
    return index / index.iloc[0] * 100


def show_widgets(monthly: pd.DataFrame) -> None:
    """Interactive plot with company/country/sector filters."""
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError as exc:  # pragma: no cover
        raise ImportError("ipywidgets is required for interactive plots") from exc

    df = monthly.copy()
    if "mdate_dt" not in df.columns:
        df["mdate_dt"] = pd.to_datetime(
            df["mdate"].astype(str), format="%Y%m", errors="coerce"
        )

    sns.set_theme(style="whitegrid", context="talk", palette="deep")

    name_options = sorted([n for n in df["name"].dropna().unique()])
    country_options = sorted([c for c in df["country"].dropna().unique()])
    dscode_options = sorted([d for d in df["dscode"].dropna().unique()])

    company_widget = widgets.SelectMultiple(
        options=name_options,
        value=tuple(name_options[:1]),
        description="Companies",
        layout=widgets.Layout(width="50%"),
    )
    country_widget = widgets.SelectMultiple(
        options=country_options,
        value=tuple(country_options),
        description="Country",
        layout=widgets.Layout(width="40%"),
    )
    dscode_widget = widgets.SelectMultiple(
        options=dscode_options,
        value=tuple(dscode_options),
        description="dscode",
        layout=widgets.Layout(width="40%"),
    )

    series_widget = widgets.ToggleButtons(
        options=["Returns series", "Index series"],
        value="Returns series",
        description="Series",
        button_style="",
    )

    metric_widget = widgets.Dropdown(
        options=[
            "RET",
            "RET11",
            "ME",
            "b",
            "h",
            "s",
            "ivol",
            "BEME",
            "OP",
            "INV",
            "MktRF",
            "SMB",
            "HML",
            "RF",
            "WML",
        ],
        value="RET",
        description="Metric",
    )

    group_widget = widgets.Dropdown(
        options=[
            "Selected companies",
            "All companies (market)",
            "By country",
            "By dscode",
        ],
        value="Selected companies",
        description="Group",
    )

    rolling_widget = widgets.Checkbox(
        value=False,
        description="Show 12M avg",
    )
    rf_widget = widgets.Checkbox(
        value=False,
        description="Include RF",
    )
    stocks_widget = widgets.Checkbox(
        value=True,
        description="Show stocks",
    )

    min_date = df["mdate_dt"].min()
    max_date = df["mdate_dt"].max()
    date_options = list(pd.date_range(min_date, max_date, freq="M"))
    if len(date_options) == 0:
        raise ValueError("No valid dates found in mdate")
    date_widget = widgets.SelectionRangeSlider(
        options=date_options,
        index=(0, len(date_options) - 1),
        description="Date (Y-M)",
        layout=widgets.Layout(width="100%"),
    )

    def plot_selected(
        companies,
        countries,
        dscodes,
        metric,
        group,
        series_type,
        date_range,
        show_rolling,
        show_rf,
        show_stocks,
    ):
        start_date, end_date = date_range
        plot_df = df[(df["mdate_dt"] >= start_date) & (df["mdate_dt"] <= end_date)]
        plot_df = plot_df[plot_df["country"].isin(countries)]

        plt.figure(figsize=(11, 5))

        is_index = series_type == "Index series"
        rf_series = (
            df[["mdate_dt", "RF"]]
            .dropna(subset=["RF"])
            .drop_duplicates(subset=["mdate_dt"])
            .set_index("mdate_dt")["RF"]
            .sort_index()
        )
        rf_series = rf_series[(rf_series.index >= start_date) & (rf_series.index <= end_date)]

        if group == "Selected companies":
            plot_df = plot_df[plot_df["name"].isin(companies)]
            if not is_index:
                if show_stocks:
                    for name, g in plot_df.groupby("name"):
                        g = g.sort_values("mdate_dt")
                        sns.lineplot(data=g, x="mdate_dt", y=metric, label=name)
            else:
                series = _value_weighted_return(plot_df)
                index = _to_index(series)
                sns.lineplot(x=index.index, y=index.values, label="Index (value-weighted)")
                if show_rolling:
                    roll = index.rolling(12).mean()
                    sns.lineplot(x=roll.index, y=roll.values, label="Index 12M avg", linestyle="--")

        elif group == "All companies (market)":
            if not is_index:
                series = _equal_weighted(plot_df, metric)
                sns.lineplot(x=series.index, y=series.values, label="Market (equal-weighted)")
                if show_rolling:
                    roll = series.rolling(12).mean()
                    sns.lineplot(x=roll.index, y=roll.values, label="Market 12M avg", linestyle="--")
            else:
                series = _value_weighted_return(plot_df)
                index = _to_index(series)
                sns.lineplot(x=index.index, y=index.values, label="Market index (value-weighted)")
                if show_rolling:
                    roll = index.rolling(12).mean()
                    sns.lineplot(x=roll.index, y=roll.values, label="Index 12M avg", linestyle="--")

        elif group == "By country":
            for country, g in plot_df.groupby("country"):
                if not is_index:
                    series = _equal_weighted(g, metric)
                    sns.lineplot(x=series.index, y=series.values, label=str(country))
                    if show_rolling:
                        roll = series.rolling(12).mean()
                        sns.lineplot(x=roll.index, y=roll.values, label=f"{country} 12M avg", linestyle="--")
                else:
                    series = _value_weighted_return(g)
                    index = _to_index(series)
                    sns.lineplot(x=index.index, y=index.values, label=f"{country} index")
                    if show_rolling:
                        roll = index.rolling(12).mean()
                        sns.lineplot(x=roll.index, y=roll.values, label=f"{country} 12M avg", linestyle="--")

        elif group == "By dscode":
            plot_df = plot_df[plot_df["dscode"].isin(dscodes)]
            for code, g in plot_df.groupby("dscode"):
                if not is_index:
                    series = _equal_weighted(g, metric)
                    sns.lineplot(x=series.index, y=series.values, label=None)
                    if show_rolling:
                        roll = series.rolling(12).mean()
                        sns.lineplot(x=roll.index, y=roll.values, label=None, linestyle="--")
                else:
                    series = _value_weighted_return(g)
                    index = _to_index(series)
                    sns.lineplot(x=index.index, y=index.values, label=None)
                    if show_rolling:
                        roll = index.rolling(12).mean()
                        sns.lineplot(x=roll.index, y=roll.values, label=None, linestyle="--")

        if show_rf and not rf_series.empty:
            if is_index:
                rf_index = _to_index(rf_series)
                sns.lineplot(x=rf_index.index, y=rf_index.values, label="RF index", color="black")
            else:
                sns.lineplot(x=rf_series.index, y=rf_series.values, label="RF", color="black")

        title = f"{metric} over time"
        if is_index:
            title = "Index level (base 100) over time"
        plt.title(title)
        plt.xlabel("Date")
        if is_index:
            plt.ylabel("Index level (base 100)")
        else:
            plt.ylabel(metric)
            if metric in {"RET", "RET11", "MktRF", "SMB", "HML", "RF", "WML"}:
                plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.gca().xaxis.set_major_locator(mdates.YearLocator(base=2))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.gca().tick_params(axis="x", rotation=0)
        if group != "By dscode":
            plt.legend(frameon=False, ncol=2)
        sns.despine()
        plt.tight_layout()
        plt.show()

    ui = widgets.VBox(
        [
            group_widget,
            series_widget,
            rolling_widget,
            rf_widget,
            stocks_widget,
            company_widget,
            country_widget,
            dscode_widget,
            metric_widget,
            date_widget,
        ]
    )
    out = widgets.interactive_output(
        plot_selected,
        {
            "companies": company_widget,
            "countries": country_widget,
            "dscodes": dscode_widget,
            "metric": metric_widget,
            "group": group_widget,
            "series_type": series_widget,
            "date_range": date_widget,
            "show_rolling": rolling_widget,
            "show_rf": rf_widget,
            "show_stocks": stocks_widget,
        },
    )
    display(ui, out)
