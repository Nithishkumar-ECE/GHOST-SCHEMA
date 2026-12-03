"""Statistical, correlation, and conditional profiler for tabular datasets."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .pii_detector import ColumnDetection


def profile_table(
    df: pd.DataFrame,
    detections: list[ColumnDetection],
) -> dict[str, Any]:
    """Build a statistical profile including marginals, Gaussian copula correlations, and conditionals."""
    det_map = {d.name: d for d in detections}
    col_profiles: dict[str, Any] = {}
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        col_str = str(col)
        det = det_map[col_str]
        series = df[col]
        if det.semantic_type == "numeric":
            numeric_cols.append(col_str)
            col_profiles[col_str] = _profile_numeric(series)
        elif det.semantic_type in {"categorical", "boolean", "city"}:
            categorical_cols.append(col_str)
            col_profiles[col_str] = _profile_categorical(series, is_bool=(det.semantic_type == "boolean"))
        elif det.semantic_type == "date":
            col_profiles[col_str] = _profile_date(series)
        elif det.semantic_type == "prefixed_id":
            col_profiles[col_str] = _profile_prefixed_id(series)
        else:
            col_profiles[col_str] = {"kind": det.semantic_type, "null_rate": det.null_rate}

    # Numeric Spearman rank correlation matrix (used for Gaussian copula synthesis)
    corr_info = _compute_numeric_correlation(df, numeric_cols)

    # Identify best conditioning categorical column (2..15 categories) to preserve category->numeric & category->category links
    cond_col = _select_conditioning_column(df, categorical_cols)
    conditionals: dict[str, Any] = {}
    if cond_col is not None:
        conditionals = _compute_conditionals(df, cond_col, numeric_cols, categorical_cols)

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": col_profiles,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "correlation": corr_info,
        "conditioning_column": cond_col,
        "conditionals": conditionals,
    }


def _profile_numeric(series: pd.Series) -> dict[str, Any]:
    num = pd.to_numeric(series, errors="coerce").dropna()
    null_rate = float(series.isna().mean())
    if len(num) == 0:
        return {
            "kind": "numeric",
            "is_int": False,
            "null_rate": null_rate,
            "min": 0.0,
            "max": 1.0,
            "mean": 0.0,
            "std": 1.0,
            "median": 0.0,
            "sorted_values": [0.0],
            "histogram": {"edges": [0.0, 1.0], "counts": [0]},
        }

    arr = num.to_numpy(dtype=float)
    is_int = bool(np.all(np.isclose(arr, np.round(arr), atol=1e-9)))
    counts, edges = np.histogram(arr, bins=min(12, max(4, int(np.sqrt(len(arr))))))
    sorted_vals = np.sort(arr)
    # Downsample empirical quantiles up to 500 points for compact profile storage
    if len(sorted_vals) > 500:
        idx = np.linspace(0, len(sorted_vals) - 1, 500).astype(int)
        quantiles = sorted_vals[idx].tolist()
    else:
        quantiles = sorted_vals.tolist()

    return {
        "kind": "numeric",
        "is_int": is_int,
        "null_rate": round(null_rate, 4),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "decimals": 0 if is_int else _infer_decimals(arr),
        "sorted_values": quantiles,
        "histogram": {
            "edges": [round(float(x), 4) for x in edges.tolist()],
            "counts": [int(c) for c in counts.tolist()],
        },
    }


def _infer_decimals(arr: np.ndarray) -> int:
    sample = arr[:100]
    for d in (1, 2, 3, 4):
        if np.all(np.isclose(sample, np.round(sample, d), atol=1e-9)):
            return d
    return 2


def _profile_categorical(series: pd.Series, is_bool: bool = False) -> dict[str, Any]:
    null_rate = float(series.isna().mean())
    non_null = series.dropna()
    if len(non_null) == 0:
        return {"kind": "categorical", "is_bool": is_bool, "null_rate": null_rate, "categories": [], "probs": [], "counts": {}}

    vc = non_null.value_counts()
    total = int(vc.sum())
    categories = [v.item() if hasattr(v, "item") else v for v in vc.index.tolist()]
    counts = [int(c) for c in vc.values.tolist()]
    probs = [c / total for c in counts]
    return {
        "kind": "categorical",
        "is_bool": is_bool,
        "null_rate": round(null_rate, 4),
        "categories": categories,
        "probs": probs,
        "counts": {str(k): int(c) for k, c in zip(categories, counts)},
    }


def _profile_date(series: pd.Series) -> dict[str, Any]:
    null_rate = float(series.isna().mean())
    non_null = series.dropna().astype(str)
    parsed = pd.to_datetime(non_null, errors="coerce").dropna()
    if len(parsed) == 0:
        return {"kind": "date", "null_rate": null_rate, "min_ts": 1704067200, "max_ts": 1735689600, "has_time": False}
    has_time = bool(non_null.str.contains(":").mean() > 0.3)
    ts = (parsed.astype("int64") // 10**9).to_numpy()
    return {
        "kind": "date",
        "null_rate": round(null_rate, 4),
        "min_ts": int(np.min(ts)),
        "max_ts": int(np.max(ts)),
        "has_time": has_time,
    }


def _profile_prefixed_id(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return {"kind": "prefixed_id", "prefix": "ID-", "width": 5, "start": 10000, "numeric_only": False}

    sample = non_null.iloc[0]
    m = re.match(r"^([A-Za-z]+[-_])(\d+)$", sample)
    if m:
        prefix = m.group(1)
        width = len(m.group(2))
        nums = non_null.str.extract(r"(\d+)$")[0].dropna().astype(int)
        start = int(nums.min()) if len(nums) else 1000
        return {"kind": "prefixed_id", "prefix": prefix, "width": width, "start": start, "numeric_only": False}

    if pd.api.types.is_numeric_dtype(series) or sample.isdigit():
        nums = pd.to_numeric(non_null, errors="coerce").dropna().astype(int)
        return {"kind": "prefixed_id", "prefix": "", "width": 0, "start": int(nums.min()) if len(nums) else 1, "numeric_only": True}

    return {"kind": "prefixed_id", "prefix": "SYN-", "width": 5, "start": 10000, "numeric_only": False}


def _compute_numeric_correlation(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, Any]:
    if len(numeric_cols) < 2 or len(df) < 3:
        return {"columns": numeric_cols, "matrix": [[1.0] * len(numeric_cols) for _ in numeric_cols] if len(numeric_cols) == 1 else []}

    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    # Fill NaNs with column medians just for rank correlation calculation
    num_df = num_df.fillna(num_df.median(numeric_only=True)).fillna(0.0)
    corr = num_df.corr(method="spearman").fillna(0.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr, 1.0)
    corr = _nearest_psd_corr(corr)
    return {
        "columns": numeric_cols,
        "matrix": [[round(float(v), 4) for v in row] for row in corr],
    }


def _nearest_psd_corr(mat: np.ndarray) -> np.ndarray:
    """Project a symmetric correlation matrix to positive semi-definite with unit diagonal."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-6)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    diag = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    corr = psd / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -0.999, 0.999)


def _select_conditioning_column(df: pd.DataFrame, categorical_cols: list[str]) -> str | None:
    best_col = None
    best_score = -1.0
    for col in categorical_cols:
        nunique = int(df[col].dropna().nunique())
        if 2 <= nunique <= 15:
            # Prefer mid-cardinality balanced categories
            balance = 1.0 - float(df[col].value_counts(normalize=True).iloc[0])
            score = balance * min(nunique, 8)
            if score > best_score:
                best_score = score
                best_col = col
    return best_col


def _compute_conditionals(
    df: pd.DataFrame,
    cond_col: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Any]:
    conditionals: dict[str, Any] = {}
    grouped = df.groupby(cond_col, dropna=True)
    for group_val, sub_df in grouped:
        if len(sub_df) < 3:
            continue
        key = str(group_val)
        num_stats: dict[str, Any] = {}
        for ncol in numeric_cols:
            vals = pd.to_numeric(sub_df[ncol], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) >= 2:
                num_stats[ncol] = {
                    "sorted_values": np.sort(vals).tolist()[:250] if len(vals) <= 250 else np.sort(vals)[np.linspace(0, len(vals) - 1, 250).astype(int)].tolist(),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
        cat_stats: dict[str, Any] = {}
        for ccol in categorical_cols:
            if ccol == cond_col:
                continue
            vc = sub_df[ccol].dropna().value_counts(normalize=True)
            if len(vc) > 0:
                cat_stats[ccol] = {
                    "categories": [v.item() if hasattr(v, "item") else v for v in vc.index.tolist()],
                    "probs": [float(p) for p in vc.values.tolist()],
                }
        conditionals[key] = {"numeric": num_stats, "categorical": cat_stats}
    return conditionals
