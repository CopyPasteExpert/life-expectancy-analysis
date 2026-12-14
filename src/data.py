"""Functions for downloading and caching the project datasets."""

from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WORLD_BANK_URL = "https://api.worldbank.org/v2/country/all/indicator/{code}"
WHO_URL = "https://ghoapi.azureedge.net/api/WHOSIS_000001"

WB_INDICATORS = {
    "gdp_per_capita": "NY.GDP.PCAP.PP.KD",
    "health_exp_per_capita": "SH.XPD.CHEX.PC.CD",
    "urban_pct": "SP.URB.TOTL.IN.ZS",
}


def fetch_world_bank_indicator(code: str, year: int) -> pd.DataFrame:
    """Download one World Bank indicator for all countries in a given year.
    Returns a DataFrame with columns ``iso3`` and ``value``.
    """
    params = {"date": year, "format": "json", "per_page": 20000}
    response = requests.get(WORLD_BANK_URL.format(code=code), params=params, timeout=60)
    response.raise_for_status()
    records = response.json()[1]   

    table = [
        {"iso3": record["countryiso3code"], "value": record["value"]} 
        for record in records
        ]
    return pd.DataFrame(table)


def fetch_who_life_expectancy(year: int) -> pd.DataFrame:
    """Download WHO life expectancy at birth (both sexes) for a given year.
    Returns a DataFrame with columns ``iso3`` and ``life_expectancy``.
    """
    params = {"$filter": f"TimeDim eq {year} and Dim1 eq 'SEX_BTSX'"}

    response = requests.get(WHO_URL, params=params, timeout=60)
    response.raise_for_status()
    records = response.json()["value"]

    table = [
        {"iso3": record["SpatialDim"], "life_expectancy": record["NumericValue"]}
        for record in records
        ]
    return pd.DataFrame(table)


def load_cached(name: str, fetch_func, *args) -> pd.DataFrame:
    """Return data/<name>.csv if it exists; otherwise download it and save it.
    Caching makes the notebook reproducible even if an API is unavailable.
    """
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = fetch_func(*args)
    df.to_csv(path, index=False)
    return df


def merge_sources(life: pd.DataFrame, wb_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the WHO table with every World Bank table on the country code."""
    merged = life
    for name, table in wb_tables.items():
        renamed = table.rename(columns={"value": name})
        merged = merged.merge(renamed, on="iso3", how="inner")
    return merged