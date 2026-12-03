"""Privacy safety and statistical fidelity evaluator comparing Real vs Synthetic twins."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .pii_detector import ColumnDetection, mask_value


def evaluate_all_tables(
    real_tables: dict[str, pd.DataFrame],
    synth_tables: dict[str, pd.DataFrame],
    detections_by_table: dict[str, list[ColumnDetection]],
) -> dict[str, Any]:
    """Evaluate fidelity and privacy safety across every table and compute aggregate scores."""
    table_reports: dict[str, Any] = {}
    fidelity_scores: list[float] = []
    privacy_scores: list[float] = []

    for tbl, real_df in real_tables.items():
        synth_df = synth_tables[tbl]
        report = evaluate_table(real_df, synth_df, detections_by_table[tbl])
        table_reports[tbl] = report
        fidelity_scores.append(report["summary"]["fidelity_score"])
        privacy_scores.append(report["summary"]["privacy_score"])

    return {
        "overall_fidelity_score": round(float(np.mean(fidelity_scores)), 1) if fidelity_scores else 100.0,
        "overall_privacy_score": round(float(np.mean(privacy_scores)), 1) if privacy_scores else 100.0,
        "tables": table_reports,
    }


def evaluate_table(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    detections: list[ColumnDetection],
) -> dict[str, Any]:
    """Compare statistical marginals, correlations, PII zero-overlap, and record distance."""
    det_map = {d.name: d for d in detections}

    numeric_comparisons: list[dict[str, Any]] = []
    categorical_comparisons: list[dict[str, Any]] = []
    col_scores: list[float] = []

    for col in real_df.columns:
        col_str = str(col)
        if col_str not in synth_df.columns:
            continue
        det = det_map.get(col_str)
        sem_type = det.semantic_type if det else "categorical"

        if sem_type == "numeric":
            comp = _compare_numeric(col_str, real_df[col], synth_df[col_str])
            numeric_comparisons.append(comp)
            col_scores.append(comp["similarity_score"])
        elif sem_type in {"categorical", "boolean", "city"}:
            comp = _compare_categorical(col_str, real_df[col], synth_df[col_str])
            categorical_comparisons.append(comp)
            col_scores.append(comp["similarity_score"])

    # Correlation comparison
    num_cols = [c["column"] for c in numeric_comparisons]
    corr_report = _compare_correlations(real_df, synth_df, num_cols)

    # Privacy checks: PII exact overlap + Nearest-Neighbor Distance to Closest Record (DCR)
    pii_audit = _audit_pii_overlap(real_df, synth_df, detections)
    dcr_metrics = _compute_dcr(real_df, synth_df, num_cols)

    marginal_avg = float(np.mean(col_scores)) if col_scores else 95.0
    corr_score = float(corr_report["similarity_score"])
    fidelity_score = round(0.70 * marginal_avg + 0.30 * corr_score, 1) if len(num_cols) >= 2 else round(marginal_avg, 1)

    overlap_penalty = pii_audit["total_leaked_values"] * 12.0
    clone_penalty = dcr_metrics["exact_clone_pct"] * 0.8
    privacy_score = round(max(0.0, min(100.0, 100.0 - overlap_penalty - clone_penalty)), 1)

    # Masked sample rows from real vs synthetic rows
    real_preview = _build_masked_preview(real_df.head(12), detections)
    synth_preview = synth_df.head(12).fillna("").to_dict(orient="records")

    return {
        "summary": {
            "real_rows": int(len(real_df)),
            "synth_rows": int(len(synth_df)),
            "fidelity_score": fidelity_score,
            "privacy_score": privacy_score,
            "marginal_similarity": round(marginal_avg, 1),
            "correlation_similarity": round(corr_score, 1),
            "pii_zero_leak": pii_audit["total_leaked_values"] == 0,
            "leaked_pii_count": pii_audit["total_leaked_values"],
        },
        "numeric_comparisons": numeric_comparisons,
        "categorical_comparisons": categorical_comparisons,
        "correlation_comparison": corr_report,
        "pii_audit": pii_audit,
        "dcr_metrics": dcr_metrics,
        "real_masked_preview": real_preview,
        "synth_preview": synth_preview,
    }


def _compare_numeric(col: str, real_s: pd.Series, synth_s: pd.Series) -> dict[str, Any]:
    r = pd.to_numeric(real_s, errors="coerce").dropna().to_numpy(dtype=float)
    s = pd.to_numeric(synth_s, errors="coerce").dropna().to_numpy(dtype=float)

    if len(r) == 0 or len(s) == 0:
        return {
            "column": col,
            "similarity_score": 100.0,
            "real_mean": 0.0,
            "synth_mean": 0.0,
            "real_std": 0.0,
            "synth_std": 0.0,
            "bins": [],
            "real_pcts": [],
            "synth_pcts": [],
        }

    lo = float(min(np.min(r), np.min(s)))
    hi = float(max(np.max(r), np.max(s)))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, 11)
    r_hist, _ = np.histogram(r, bins=edges)
    s_hist, _ = np.histogram(s, bins=edges)
    r_p = r_hist / max(r_hist.sum(), 1)
    s_p = s_hist / max(s_hist.sum(), 1)

    js_sim = _jensen_shannon_similarity(r_p, s_p)
    r_mean, s_mean = float(np.mean(r)), float(np.mean(s))
    r_std, s_std = float(np.std(r)), float(np.std(s))

    bin_labels = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
    return {
        "column": col,
        "similarity_score": round(js_sim * 100.0, 1),
        "real_mean": round(r_mean, 2),
        "synth_mean": round(s_mean, 2),
        "real_std": round(r_std, 2),
        "synth_std": round(s_std, 2),
        "bins": bin_labels,
        "real_pcts": [round(float(x) * 100, 1) for x in r_p],
        "synth_pcts": [round(float(x) * 100, 1) for x in s_p],
    }


def _compare_categorical(col: str, real_s: pd.Series, synth_s: pd.Series) -> dict[str, Any]:
    r_vc = real_s.dropna().astype(str).value_counts(normalize=True)
    s_vc = synth_s.dropna().astype(str).value_counts(normalize=True)
    all_cats = list(dict.fromkeys(list(r_vc.index[:10]) + list(s_vc.index[:10])))

    r_p = np.array([float(r_vc.get(c, 0.0)) for c in all_cats])
    s_p = np.array([float(s_vc.get(c, 0.0)) for c in all_cats])
    r_sum = r_p.sum() or 1.0
    s_sum = s_p.sum() or 1.0
    tvd = 0.5 * float(np.sum(np.abs(r_p / r_sum - s_p / s_sum)))
    sim = max(0.0, 1.0 - tvd)

    return {
        "column": col,
        "similarity_score": round(sim * 100.0, 1),
        "categories": all_cats,
        "real_pcts": [round(float(r_vc.get(c, 0.0)) * 100, 1) for c in all_cats],
        "synth_pcts": [round(float(s_vc.get(c, 0.0)) * 100, 1) for c in all_cats],
    }


def _compare_correlations(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    num_cols: list[str],
) -> dict[str, Any]:
    if len(num_cols) < 2:
        return {"columns": num_cols, "real_matrix": [], "synth_matrix": [], "similarity_score": 100.0}

    r_num = real_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    s_num = synth_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    r_corr = r_num.corr(method="spearman").fillna(0.0).to_numpy(dtype=float, copy=True)
    s_corr = s_num.corr(method="spearman").fillna(0.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(r_corr, 1.0)
    np.fill_diagonal(s_corr, 1.0)

    k = len(num_cols)
    # Off-diagonal MAE similarity
    mask = ~np.eye(k, dtype=bool)
    mae = float(np.mean(np.abs(r_corr[mask] - s_corr[mask]))) if np.any(mask) else 0.0
    sim = max(0.0, min(100.0, (1.0 - mae) * 100.0))

    return {
        "columns": num_cols,
        "real_matrix": [[round(float(v), 3) for v in row] for row in r_corr],
        "synth_matrix": [[round(float(v), 3) for v in row] for row in s_corr],
        "similarity_score": round(sim, 1),
    }


def _audit_pii_overlap(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    detections: list[ColumnDetection],
) -> dict[str, Any]:
    checked_cols: list[dict[str, Any]] = []
    total_leaked = 0

    for det in detections:
        if det.pii_risk not in {"HIGH", "MEDIUM"}:
            continue
        if det.name not in synth_df.columns or det.name not in real_df.columns:
            continue
        # City/low risk or foreign keys aren't checked as direct PII identity leaks; check direct PII/IDs
        if det.semantic_type in {"city", "date", "categorical", "numeric", "boolean"}:
            continue
        if det.is_foreign_key:
            continue

        real_vals = set(real_df[det.name].dropna().astype(str).tolist())
        synth_vals = set(synth_df[det.name].dropna().astype(str).tolist())
        overlap = real_vals.intersection(synth_vals)
        leaked = len(overlap)
        total_leaked += leaked
        checked_cols.append(
            {
                "column": det.name,
                "semantic_type": det.semantic_type,
                "pii_risk": det.pii_risk,
                "real_unique": len(real_vals),
                "synth_unique": len(synth_vals),
                "exact_overlap_count": leaked,
                "status": "PASS" if leaked == 0 else "WARN",
            }
        )

    return {
        "checked_columns": checked_cols,
        "total_leaked_values": total_leaked,
    }


def _compute_dcr(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    num_cols: list[str],
) -> dict[str, Any]:
    if not num_cols or len(real_df) == 0 or len(synth_df) == 0:
        return {"median_dcr": 0.0, "min_dcr": 0.0, "exact_clone_pct": 0.0}

    r_mat = real_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    s_mat = synth_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    means = np.mean(r_mat, axis=0)
    stds = np.std(r_mat, axis=0)
    stds[stds < 1e-9] = 1.0

    r_norm = (r_mat - means) / stds
    s_norm = (s_mat[:min(400, len(s_mat))] - means) / stds

    # Pairwise distances (bounded to 400x1000 for instant local execution)
    r_sub = r_norm[:min(1000, len(r_norm))]
    dists = np.sqrt(np.sum((s_norm[:, None, :] - r_sub[None, :, :]) ** 2, axis=2))
    min_dists = np.min(dists, axis=1)
    exact_clones = float(np.mean(min_dists < 1e-6) * 100.0)

    return {
        "median_dcr": round(float(np.median(min_dists)), 3),
        "min_dcr": round(float(np.min(min_dists)), 3),
        "exact_clone_pct": round(exact_clones, 2),
    }


def _jensen_shannon_similarity(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    jsd = max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))
    return 1.0 - float(np.sqrt(jsd))


def _build_masked_preview(df: pd.DataFrame, detections: list[ColumnDetection]) -> list[dict[str, Any]]:
    det_map = {d.name: d for d in detections}
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        item: dict[str, Any] = {}
        for col in df.columns:
            col_str = str(col)
            val = row[col]
            det = det_map.get(col_str)
            if det and det.pii_risk in {"HIGH", "MEDIUM"}:
                item[col_str] = mask_value(val, det.semantic_type)
            else:
                item[col_str] = "" if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
        rows.append(item)
    return rows
