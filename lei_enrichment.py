from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

GLEIF_BASE = "https://api.gleif.org/api/v1/lei-records"


def _safe_get(obj: dict, path: list[str], default: str | None = None) -> str | None:
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    if isinstance(cur, dict) and "name" in cur:
        return cur.get("name")
    return cur


def fetch_lei_record(isin: str, session: requests.Session) -> dict | None:
    url = f"{GLEIF_BASE}?filter[isin]={isin}"
    resp = session.get(url, timeout=30)
    if resp.status_code != 200:
        return None
    payload = resp.json()
    data = payload.get("data", [])
    return data[0] if data else None


def record_to_row(isin: str, record: dict | None) -> dict:
    if not record:
        return {
            "ISIN": isin,
            "LEI": None,
            "legal_name": None,
            "legal_form": None,
            "entity_status": None,
            "registration_status": None,
            "legal_jurisdiction": None,
            "country": None,
            "legal_address": None,
            "headquarters_address": None,
            "entity_category": None,
            "entity_subcategory": None,
        }

    attrs = record.get("attributes", {})
    entity = attrs.get("entity", {})
    registration = attrs.get("registration", {})

    legal_addr = _safe_get(entity, ["legalAddress", "addressLines"]) or []
    hq_addr = _safe_get(entity, ["headquartersAddress", "addressLines"]) or []

    return {
        "ISIN": isin,
        "LEI": attrs.get("lei"),
        "legal_name": _safe_get(entity, ["legalName", "name"]),
        "legal_form": _safe_get(entity, ["legalForm", "id"]),
        "entity_status": _safe_get(entity, ["status"]),
        "registration_status": _safe_get(registration, ["status"]),
        "legal_jurisdiction": _safe_get(entity, ["legalJurisdiction"]),
        "country": _safe_get(entity, ["legalAddress", "country"]),
        "legal_address": ", ".join(legal_addr) if isinstance(legal_addr, list) else None,
        "headquarters_address": ", ".join(hq_addr) if isinstance(hq_addr, list) else None,
        "entity_category": _safe_get(entity, ["category"]),
        "entity_subcategory": _safe_get(entity, ["subCategory"]),
    }


def build_lei_dataframe(isins: Iterable[str], sleep: float = 0.2) -> pd.DataFrame:
    rows = []
    with requests.Session() as session:
        for isin in isins:
            record = fetch_lei_record(isin, session)
            rows.append(record_to_row(isin, record))
            time.sleep(sleep)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ISIN->LEI descriptive dataframe")
    parser.add_argument("--firms", default="DE_AT_CH_firms.csv", help="Firms CSV with ISIN")
    parser.add_argument("--output", default="lei_info.csv", help="Output CSV")
    parser.add_argument("--sleep", type=float, default=0.2, help="Seconds to sleep between API calls")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of ISINs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    firms_path = Path(args.firms)
    if not firms_path.exists():
        raise FileNotFoundError(f"Missing firms file: {firms_path}")

    firms = pd.read_csv(firms_path)
    isins = firms["ISIN"].dropna().unique().tolist()
    if args.limit is not None:
        isins = isins[: args.limit]

    df = build_lei_dataframe(isins, sleep=args.sleep)
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
