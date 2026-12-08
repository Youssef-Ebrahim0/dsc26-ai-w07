"""Population Stability Index and a drift report. You write this file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Drop NaNs from both; `ValueError` if either is then empty. Interior bin edges are
    `np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])`; a value's bin is
    `np.searchsorted(edges, x, side="right")`. Compute the proportion of each side in each bin,
    floor each proportion at `eps`, then return `sum((c - r) * ln(c / r))` over the bins.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must be non-empty after dropping NaNs")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    n_actual_bins = len(edges) + 1

    ref_bins = np.searchsorted(edges, ref, side="right")
    cur_bins = np.searchsorted(edges, cur, side="right")

    r = np.maximum(np.bincount(ref_bins, minlength=n_actual_bins) / ref.size, eps)
    c = np.maximum(np.bincount(cur_bins, minlength=n_actual_bins) / cur.size, eps)

    return float(np.sum((c - r) * np.log(c / r)))


def categorical_psi(reference, current, eps: float = 1e-4) -> float:
    """PSI for a categorical column.

    Drop missing values, compare as strings. Categories are the union of both sides (so a
    category that is new in `current` still counts). Same flooring and formula as `psi`.
    """
    ref_s = pd.Series(reference).dropna().astype(str)
    cur_s = pd.Series(current).dropna().astype(str)
    if ref_s.empty or cur_s.empty:
        raise ValueError("reference and current must be non-empty after dropping missing values")

    ref_counts = ref_s.value_counts(normalize=True)
    cur_counts = cur_s.value_counts(normalize=True)
    categories = sorted(set(ref_counts.index) | set(cur_counts.index))

    r = np.maximum(np.array([float(ref_counts.get(cat, 0.0)) for cat in categories]), eps)
    c = np.maximum(np.array([float(cur_counts.get(cat, 0.0)) for cat in categories]), eps)

    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref_df, cur_df, numeric: list[str], categorical: list[str],
                 threshold: float = 0.2) -> dict:
    """Drift report over the given numeric and categorical columns.

    Returns `{"columns": {col: {"psi", "missing_rate_ref", "missing_rate_cur", "drifted"}},
    "drifted_columns": [...]}`. `drifted` is true when `psi >= threshold` or the column's
    missing rate changed by 0.1 or more (absolute). `drifted_columns` is sorted.
    """
    columns: dict[str, dict] = {}

    for cols, psi_fn in ((numeric, psi), (categorical, categorical_psi)):
        for col in cols:
            col_psi = psi_fn(ref_df[col], cur_df[col])
            miss_ref = float(ref_df[col].isna().mean())
            miss_cur = float(cur_df[col].isna().mean())
            drifted = bool(col_psi >= threshold or abs(miss_cur - miss_ref) >= 0.1)
            columns[col] = {
                "psi": col_psi,
                "missing_rate_ref": miss_ref,
                "missing_rate_cur": miss_cur,
                "drifted": drifted,
            }

    drifted_columns = sorted(col for col, info in columns.items() if info["drifted"])
    return {"columns": columns, "drifted_columns": drifted_columns}
