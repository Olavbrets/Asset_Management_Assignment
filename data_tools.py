from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class DataPaths:
    monthly: str | Path = "DE_AT_CH_data_monthly.csv"
    annual: str | Path = "DE_AT_CH_data_annual.csv"
    firms: str | Path = "DE_AT_CH_firms.csv"
    factors: str | Path = "Europe_FF_Factors.csv"


def _read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def load_data(paths: DataPaths | None = None) -> pd.DataFrame:
    """Load and merge all CSVs into one plotting-ready dataframe."""
    if paths is None:
        paths = DataPaths()

    monthly = _read_csv(paths.monthly)
    annual = _read_csv(paths.annual)
    firms = _read_csv(paths.firms)
    factors = _read_csv(paths.factors)

    # Merge firm metadata into monthly data
    monthly = monthly.merge(firms, on="ISIN", how="left")

    # Add fiscal-year annual data at the last available month per firm-year
    monthly["mdate"] = monthly["mdate"].astype(int)
    monthly["year"] = monthly["mdate"] // 100
    last_month = (
        monthly.groupby(["ISIN", "year"], as_index=False)["mdate"]
        .max()
        .rename(columns={"mdate": "mdate_year_end"})
    )
    monthly = monthly.merge(last_month, on=["ISIN", "year"], how="left")
    annual = annual.rename(columns={"fyear": "year"})
    monthly = monthly.merge(annual, on=["ISIN", "year"], how="left")
    mask_year_end = monthly["mdate"] == monthly["mdate_year_end"]
    for col in ["BEME", "OP", "INV"]:
        monthly.loc[~mask_year_end, col] = pd.NA
    monthly = monthly.drop(columns=["mdate_year_end"])

    # Merge Europe Fama-French factors on month
    factors["mdate"] = factors["mdate"].astype(int)
    monthly = monthly.merge(factors, on="mdate", how="left")

    # Add datetime version of mdate for plotting
    monthly["mdate_dt"] = pd.to_datetime(
        monthly["mdate"].astype(str), format="%Y%m", errors="coerce"
    )

    return monthly
