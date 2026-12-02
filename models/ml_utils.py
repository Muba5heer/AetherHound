"""Shared ML feature normalization and DataFrame alignment helpers."""

import re
import pandas as pd

_ALIASES = {
    "zero_crossing_rate": "zcr",
    "zerocrossingrate": "zcr",
    "spectral_centroid": "centroid",
    "spectral_bandwidth": "bandwidth",
    "spectral_rolloff": "rolloff",
}


def normalize_column_name(name: str) -> str:
    """Normalize feature column names so legacy and canonical headers match."""
    cleaned = str(name).strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return _ALIASES.get(cleaned, cleaned)


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with normalized column names."""
    out = df.copy()
    out.columns = [normalize_column_name(c) for c in out.columns]
    return out


def align_features_to_model(
    df: pd.DataFrame, expected_columns: list[str]
) -> pd.DataFrame:
    """Validate and reorder feature columns to match the trained model's schema."""
    normalized_df = normalize_dataframe_columns(df)
    normalized_expected = [normalize_column_name(c) for c in expected_columns]

    missing = [
        expected
        for expected, norm in zip(expected_columns, normalized_expected)
        if norm not in normalized_df.columns
    ]
    if missing:
        raise ValueError(f"Missing required audio features: {missing}")

    aligned = normalized_df[normalized_expected].copy()
    aligned.columns = expected_columns
    return aligned
