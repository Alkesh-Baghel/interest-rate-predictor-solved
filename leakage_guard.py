"""Utilities to prevent look-ahead bias when training the macro forecasting models."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping

import pandas as pd

# Publication delays (in months) for slow-moving macroeconomic series.
# Keys default to FRED series identifiers so they stay stable across renames.
PUBLISH_LAG: Dict[str, int] = {
    "GDPC1": 2,       # Real GDP released with a two-month delay
    "USSTHPI": 2,     # FHFA house price index
    "CSUSHPINSA": 2,  # Case-Shiller home price index
    "CPIAUCSL": 1,    # CPI released with a one-month delay
    "PAYEMS": 1,      # Non-farm payroll employment (monthly jobs report)
}

# Map FRED identifiers to the column names used elsewhere in the project.
_ALIAS_MAP: Dict[str, Iterable[str]] = {
    "GDPC1": ["GDP"],
    "USSTHPI": ["HPI"],
    "CSUSHPINSA": ["CaseShiller"],
    "CPIAUCSL": ["CPI"],
    # PAYEMS is not currently fetched, but include obvious aliases for future use.
    "PAYEMS": ["PAYEMS", "NonFarmPayroll", "Employment"],
}


def apply_publication_lag(
    df: pd.DataFrame,
    lag_config: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Shift macro series backwards so the model only sees data known at prediction time.

    Parameters
    ----------
    df:
        DataFrame containing aligned macroeconomic series.
    lag_config:
        Optional override for the publication lag mapping (defaults to :data:`PUBLISH_LAG`).

    Returns
    -------
    pd.DataFrame
        A *copy* of ``df`` with the specified columns shifted by their publication delays.

    Notes
    -----
    The function is idempotent: if it detects that the returned DataFrame has already
    been lag-adjusted in an earlier step (via ``DataFrame.attrs``), it simply returns
    the input reference without applying a second shift.
    """
    if df is None:
        raise ValueError("Expected a DataFrame, received None")

    if df.attrs.get("_publication_lag_applied"):
        return df

    lags = dict(PUBLISH_LAG if lag_config is None else lag_config)
    shifted = df.copy()

    for series_id, lag in lags.items():
        if lag is None or lag <= 0:
            continue

        candidate_names = [series_id, *(_ALIAS_MAP.get(series_id, []))]

        for name in candidate_names:
            if name in shifted.columns:
                shifted[name] = shifted[name].shift(lag)

    shifted.attrs["_publication_lag_applied"] = True
    return shifted

__all__ = ["apply_publication_lag", "PUBLISH_LAG"]
