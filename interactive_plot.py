from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def _equal_weighted(df: pd.DataFrame, metric: str) -> pd.Series:
    return df.groupby("mdate_dt")[metric].mean()


def _value_weighted_return(df: pd.DataFrame) -> pd.Series:
    df = df.dropna(subset=["RET", "ME"])
    return df.groupby("mdate_dt").apply(
        lambda g: (g["RET"] * g["ME"]).sum() / g["ME"].sum()
    )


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

    view_widget = widgets.Dropdown(
        options=["Raw series", "Index view (value-weighted)"],
        value="Raw series",
        description="View",
    )

    min_date = df["mdate_dt"].min()
    max_date = df["mdate_dt"].max()
    date_options = list(pd.date_range(min_date, max_date, freq="M"))
    if len(date_options) == 0:
        raise ValueError("No valid dates found in mdate")
    date_widget = widgets.SelectionRangeSlider(
        options=date_options,
        index=(0, len(date_options) - 1),
        description="Date",
        layout=widgets.Layout(width="60%"),
    )

    def plot_selected(companies, countries, dscodes, metric, group, view, date_range):
        start_date, end_date = date_range
        plot_df = df[(df["mdate_dt"] >= start_date) & (df["mdate_dt"] <= end_date)]

        plt.figure(figsize=(10, 4))

        if group == "Selected companies":
            plot_df = plot_df[plot_df["name"].isin(companies)]
            if view == "Raw series":
                for name, g in plot_df.groupby("name"):
                    g = g.sort_values("mdate_dt")
                    plt.plot(g["mdate_dt"], g[metric], label=name)
            else:
                series = _value_weighted_return(plot_df)
                plt.plot(series.index, series.values, label="Index (value-weighted)")

        elif group == "All companies (market)":
            if view == "Raw series":
                series = _equal_weighted(plot_df, metric)
                plt.plot(series.index, series.values, label="Market (equal-weighted)")
            else:
                series = _value_weighted_return(plot_df)
                plt.plot(series.index, series.values, label="Market (value-weighted)")

        elif group == "By country":
            plot_df = plot_df[plot_df["country"].isin(countries)]
            for country, g in plot_df.groupby("country"):
                if view == "Raw series":
                    series = _equal_weighted(g, metric)
                    plt.plot(series.index, series.values, label=str(country))
                else:
                    series = _value_weighted_return(g)
                    plt.plot(series.index, series.values, label=f"{country} (value-weighted)")

        elif group == "By dscode":
            plot_df = plot_df[plot_df["dscode"].isin(dscodes)]
            for code, g in plot_df.groupby("dscode"):
                if view == "Raw series":
                    series = _equal_weighted(g, metric)
                    plt.plot(series.index, series.values, label=str(code))
                else:
                    series = _value_weighted_return(g)
                    plt.plot(series.index, series.values, label=f"{code} (value-weighted)")

        plt.title(f"{metric} over time")
        plt.xlabel("Date")
        plt.ylabel(metric if view == "Raw series" else "Value-weighted RET")
        plt.legend()
        plt.tight_layout()
        plt.show()

    ui = widgets.VBox(
        [
            group_widget,
            view_widget,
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
            "view": view_widget,
            "date_range": date_widget,
        },
    )
    display(ui, out)
