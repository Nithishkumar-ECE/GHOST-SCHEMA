"""Correlation-aware, zero-overlap synthetic twin generator."""

from __future__ import annotations

import hashlib
import random
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .pii_detector import ColumnDetection, mask_value


FIRST_NAMES = [
    "Aarav", "Elena", "Marcus", "Priya", "Liam", "Nadia", "Julian", "Sana",
    "Owen", "Ananya", "Caleb", "Maya", "Rohan", "Clara", "Isaac", "Zara",
    "Kabir", "Freya", "Adrian", "Neha", "Mateo", "Iris", "Vikram", "Chloe",
    "Daniel", "Meera", "Lucas", "Tara", "Siddharth", "Hannah", "Leo", "Riya",
    "Rowan", "Leila", "Gideon", "Kavya", "Jasper", "Nora", "Arnav", "Tessa",
    "Soren", "Diya", "Milo", "Amara", "Felix", "Ishaan", "Camille", "Reyansh",
    "Hugo", "Anika", "Darius", "Sienna", "Kieran", "Mira", "Theo", "Zoya",
]

LAST_NAMES = [
    "Mercer", "Keller", "Vance", "Sterling", "Walsh", "Lawson", "Grant", "Reed",
    "Cross", "Whitaker", "Holloway", "Bramwell", "Caldwell", "Thorne", "Kensington", "Vaughn",
    "Sharma", "Patel", "Nair", "Mehta", "Kapoor", "Hayes", "Iyer", "Bennett",
    "Verma", "Foster", "Reddy", "Joshi", "Rivera", "Rao", "Gupta", "Kim",
    "Bhat", "Menon", "Carter", "Desai", "Kulkarni", "Sinha", "Boyle", "Donovan",
    "Fletcher", "Gallagher", "Hollis", "Jennings", "Kerr", "Lombard", "Manning", "Nolan",
    "Osborne", "Pendleton", "Quinn", "Ramirez", "Sato", "Takahashi", "Upton", "Whitman",
]

STREETS = [
    "Oakridge Ave", "Cedar Lane", "Maple Crest Dr", "Harbor View Blvd",
    "Indiranagar 12th Main", "Silverwood Pkwy", "Lakeside Terrace", "Parkview Rd",
    "Summit Ridge Way", "Banyan Grove St", "Highland Crossing", "Beacon Hill Rd",
]

EMAIL_DOMAINS = [
    "synmail.org", "example.net", "twinbox.io", "privacy-safe.dev", "mockmail.co",
]


def synthesize_all_tables(
    tables: dict[str, pd.DataFrame],
    detections_by_table: dict[str, list[ColumnDetection]],
    profiles_by_table: dict[str, dict[str, Any]],
    foreign_keys: dict[str, list[dict[str, str]]] | None = None,
    row_counts: dict[str, int] | None = None,
    scale_factor: float = 1.0,
    privacy_noise: float = 0.25,
    preserve_correlations: bool = True,
    seed: int = 42,
    column_overrides: dict[str, dict[str, dict[str, str]]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Synthesize all tables in topological dependency order to preserve foreign keys."""
    fk_map = foreign_keys or {}
    order = _topological_table_order(list(tables.keys()), fk_map)
    synth_tables: dict[str, pd.DataFrame] = {}

    for idx, tbl in enumerate(order):
        orig_df = tables[tbl]
        target_rows = (
            int(row_counts[tbl])
            if row_counts and tbl in row_counts
            else max(1, int(round(len(orig_df) * scale_factor)))
        )
        overrides = (column_overrides or {}).get(tbl, {})
        synth_tables[tbl] = synthesize_table(
            orig_df=orig_df,
            detections=detections_by_table[tbl],
            profile=profiles_by_table[tbl],
            n_rows=target_rows,
            privacy_noise=privacy_noise,
            preserve_correlations=preserve_correlations,
            seed=seed + idx * 101,
            foreign_keys=fk_map.get(tbl, []),
            synthesized_parents=synth_tables,
            overrides=overrides,
        )

    return synth_tables


def _topological_table_order(
    table_names: list[str],
    fk_map: dict[str, list[dict[str, str]]],
) -> list[str]:
    remaining = list(table_names)
    ordered: list[str] = []
    while remaining:
        progressed = False
        for tbl in list(remaining):
            deps = {fk["ref_table"] for fk in fk_map.get(tbl, []) if fk["ref_table"] != tbl}
            if deps.issubset(set(ordered)):
                ordered.append(tbl)
                remaining.remove(tbl)
                progressed = True
        if not progressed:
            ordered.extend(remaining)
            break
    return ordered


def synthesize_table(
    orig_df: pd.DataFrame,
    detections: list[ColumnDetection],
    profile: dict[str, Any],
    n_rows: int,
    privacy_noise: float = 0.25,
    preserve_correlations: bool = True,
    seed: int = 42,
    foreign_keys: list[dict[str, str]] | None = None,
    synthesized_parents: dict[str, pd.DataFrame] | None = None,
    overrides: dict[str, dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Synthesize a single table with Gaussian copula numeric correlation and zero-leak PII."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    privacy_noise = float(np.clip(privacy_noise, 0.0, 1.0))

    det_map = {d.name: d for d in detections}
    fk_lookup = {fk["column"]: fk for fk in (foreign_keys or [])}
    overrides = overrides or {}

    # Effective semantic type and action per column
    effective_type: dict[str, str] = {}
    effective_action: dict[str, str] = {}
    active_cols: list[str] = []
    for col in orig_df.columns:
        col_str = str(col)
        det = det_map[col_str]
        ov = overrides.get(col_str, {})
        sem_t = ov.get("semantic_type") or det.semantic_type
        act = ov.get("action") or det.recommended_action
        effective_type[col_str] = sem_t
        effective_action[col_str] = act
        if act != "drop":
            active_cols.append(col_str)

    out: dict[str, list[Any] | np.ndarray] = {}

    # 1. Conditioning categorical column first (if active and preserve_distribution)
    cond_col = profile.get("conditioning_column")
    cond_values: list[Any] | None = None
    if (
        cond_col
        and cond_col in active_cols
        and effective_action.get(cond_col) == "preserve_distribution"
        and cond_col in profile.get("columns", {})
    ):
        cond_prof = profile["columns"][cond_col]
        cond_values = _sample_categorical(
            cond_prof, n_rows=n_rows, rng=rng, privacy_noise=privacy_noise
        )
        out[cond_col] = cond_values

    # 2. Numeric columns via Gaussian Copula + conditional/global quantile mapping
    numeric_cols = [
        c for c in profile.get("numeric_columns", [])
        if c in active_cols and effective_action.get(c) == "preserve_distribution"
    ]
    if numeric_cols:
        uniform_samples = _sample_copula_uniforms(
            numeric_cols=numeric_cols,
            corr_info=profile.get("correlation", {}),
            n_rows=n_rows,
            rng=rng,
            preserve_correlations=preserve_correlations,
            privacy_noise=privacy_noise,
        )
        conditionals = profile.get("conditionals", {})
        for j, ncol in enumerate(numeric_cols):
            col_prof = profile["columns"][ncol]
            u_col = uniform_samples[:, j]
            vals = _map_uniforms_to_numeric(
                u_col=u_col,
                col_prof=col_prof,
                cond_values=cond_values,
                conditionals=conditionals,
                ncol=ncol,
                privacy_noise=privacy_noise,
                rng=rng,
            )
            out[ncol] = _apply_nulls(vals, col_prof.get("null_rate", 0.0), rng)

    # 3. Pre-generate synthetic person names per row if name + email/username appear together
    synth_names = _generate_person_names(n_rows, py_rng, orig_df, active_cols, effective_type)

    # 4. Remaining columns
    for col_str in active_cols:
        if col_str in out:
            continue

        action = effective_action[col_str]
        sem_type = effective_type[col_str]
        col_prof = profile.get("columns", {}).get(col_str, {})
        orig_series = orig_df[col_str]
        orig_set = set(orig_series.dropna().astype(str).tolist())
        null_rate = float(col_prof.get("null_rate", orig_series.isna().mean()))

        if action == "mask_redact":
            vals = [mask_value(v, sem_type) if pd.notna(v) else None for v in orig_series.sample(n=n_rows, replace=True, random_state=seed).tolist()]
            out[col_str] = vals
            continue

        if col_str in fk_lookup and synthesized_parents:
            fk = fk_lookup[col_str]
            parent_df = synthesized_parents.get(fk["ref_table"])
            if parent_df is not None and fk["ref_column"] in parent_df.columns and len(parent_df) > 0:
                pool = parent_df[fk["ref_column"]].dropna().tolist()
                if pool:
                    sampled = [py_rng.choice(pool) for _ in range(n_rows)]
                    out[col_str] = _apply_nulls(sampled, null_rate, rng)
                    continue

        if sem_type in {"categorical", "boolean", "city"} and action == "preserve_distribution":
            conditionals = profile.get("conditionals", {})
            if cond_values is not None and conditionals:
                vals = _sample_conditional_categorical(
                    col_str=col_str,
                    col_prof=col_prof,
                    cond_values=cond_values,
                    conditionals=conditionals,
                    n_rows=n_rows,
                    rng=rng,
                    privacy_noise=privacy_noise,
                )
            else:
                vals = _sample_categorical(col_prof, n_rows=n_rows, rng=rng, privacy_noise=privacy_noise)
            out[col_str] = _apply_nulls(vals, null_rate, rng)
            continue

        if sem_type == "date":
            vals = _sample_dates(col_prof, n_rows=n_rows, rng=rng)
            out[col_str] = _apply_nulls(vals, null_rate, rng)
            continue

        if sem_type == "prefixed_id" or action == "synthesize_id":
            vals = _generate_ids(col_prof, sem_type=sem_type, n_rows=n_rows, orig_set=orig_set, py_rng=py_rng)
            out[col_str] = _apply_nulls(vals, null_rate, rng)
            continue

        # Synthesize PII or free text with strict zero-overlap against orig_set
        vals = _generate_pii_column(
            sem_type=sem_type,
            n_rows=n_rows,
            orig_set=orig_set,
            synth_names=synth_names,
            py_rng=py_rng,
            col_name=col_str,
        )
        out[col_str] = _apply_nulls(vals, null_rate, rng)

    # Preserve original column order (minus dropped)
    ordered_data = {col: out[col] for col in active_cols if col in out}
    return pd.DataFrame(ordered_data)


def _sample_copula_uniforms(
    numeric_cols: list[str],
    corr_info: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    preserve_correlations: bool,
    privacy_noise: float,
) -> np.ndarray:
    k = len(numeric_cols)
    if not preserve_correlations or k < 2 or not corr_info.get("matrix"):
        return rng.uniform(1e-4, 1.0 - 1e-4, size=(n_rows, k))

    corr_cols = corr_info["columns"]
    full_mat = np.array(corr_info["matrix"], dtype=float)
    idx = [corr_cols.index(c) for c in numeric_cols if c in corr_cols]
    if len(idx) != k:
        return rng.uniform(1e-4, 1.0 - 1e-4, size=(n_rows, k))

    sub_corr = full_mat[np.ix_(idx, idx)]
    # Attenuate correlation slightly when privacy_noise is very high (> 0.6)
    atten = 1.0 - 0.25 * max(0.0, privacy_noise - 0.3)
    sub_corr = sub_corr * atten
    np.fill_diagonal(sub_corr, 1.0)

    z = rng.multivariate_normal(mean=np.zeros(k), cov=sub_corr, size=n_rows)
    u = norm.cdf(z)
    return np.clip(u, 1e-4, 1.0 - 1e-4)


def _map_uniforms_to_numeric(
    u_col: np.ndarray,
    col_prof: dict[str, Any],
    cond_values: list[Any] | None,
    conditionals: dict[str, Any],
    ncol: str,
    privacy_noise: float,
    rng: np.random.Generator,
) -> list[Any]:
    global_sorted = np.array(col_prof.get("sorted_values") or [0.0], dtype=float)
    c_min = float(col_prof.get("min", 0.0))
    c_max = float(col_prof.get("max", 1.0))
    c_std = float(col_prof.get("std", 0.0))
    is_int = bool(col_prof.get("is_int", False))
    decimals = int(col_prof.get("decimals", 2))

    raw_vals = np.empty(len(u_col), dtype=float)

    if cond_values is not None and conditionals:
        # Blend global and conditional quantiles
        for i, (u, cat) in enumerate(zip(u_col, cond_values)):
            cat_key = str(cat)
            cond_sorted = (
                conditionals.get(cat_key, {})
                .get("numeric", {})
                .get(ncol, {})
                .get("sorted_values")
            )
            arr = np.array(cond_sorted, dtype=float) if cond_sorted and len(cond_sorted) >= 2 else global_sorted
            raw_vals[i] = _interp_quantile(u, arr)
    else:
        grid = np.linspace(0.0, 1.0, len(global_sorted))
        raw_vals = np.interp(u_col, grid, global_sorted)

    # Calibrated privacy noise so no synthetic value clones exact real points
    if c_std > 0 and privacy_noise > 0:
        jitter_scale = c_std * (0.04 + 0.22 * privacy_noise)
        raw_vals = raw_vals + rng.normal(0.0, jitter_scale, size=len(raw_vals))
        raw_vals = np.clip(raw_vals, c_min, c_max)

    if is_int:
        return [int(round(v)) for v in raw_vals]
    return [round(float(v), decimals) for v in raw_vals]


def _interp_quantile(u: float, sorted_arr: np.ndarray) -> float:
    if len(sorted_arr) == 1:
        return float(sorted_arr[0])
    pos = u * (len(sorted_arr) - 1)
    lo = int(np.floor(pos))
    hi = min(len(sorted_arr) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_arr[lo] * (1.0 - frac) + sorted_arr[hi] * frac)


def _sample_categorical(
    col_prof: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    privacy_noise: float,
) -> list[Any]:
    cats = col_prof.get("categories") or []
    probs = col_prof.get("probs") or []
    if not cats:
        return [None] * n_rows

    p = np.array(probs, dtype=float)
    if len(cats) > 1 and privacy_noise > 0:
        uniform = np.full(len(cats), 1.0 / len(cats))
        alpha = 0.12 * privacy_noise
        p = (1.0 - alpha) * p + alpha * uniform
    p = p / p.sum()
    idx = rng.choice(len(cats), size=n_rows, p=p)
    return [cats[i] for i in idx]


def _sample_conditional_categorical(
    col_str: str,
    col_prof: dict[str, Any],
    cond_values: list[Any],
    conditionals: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    privacy_noise: float,
) -> list[Any]:
    out: list[Any] = []
    for cat in cond_values:
        cat_info = conditionals.get(str(cat), {}).get("categorical", {}).get(col_str)
        if cat_info and cat_info.get("categories"):
            sub_prof = {"categories": cat_info["categories"], "probs": cat_info["probs"]}
            out.append(_sample_categorical(sub_prof, 1, rng, privacy_noise)[0])
        else:
            out.append(_sample_categorical(col_prof, 1, rng, privacy_noise)[0])
    return out


def _sample_dates(col_prof: dict[str, Any], n_rows: int, rng: np.random.Generator) -> list[str]:
    min_ts = int(col_prof.get("min_ts", 1704067200))
    max_ts = int(col_prof.get("max_ts", 1735689600))
    if max_ts <= min_ts:
        max_ts = min_ts + 86400
    has_time = bool(col_prof.get("has_time", False))
    sampled_ts = rng.integers(min_ts, max_ts + 1, size=n_rows)
    fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
    return [datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime(fmt) for ts in sampled_ts]


def _generate_ids(
    col_prof: dict[str, Any],
    sem_type: str,
    n_rows: int,
    orig_set: set[str],
    py_rng: random.Random,
) -> list[Any]:
    if sem_type == "uuid":
        vals = []
        while len(vals) < n_rows:
            candidate = str(uuid.UUID(int=py_rng.getrandbits(128)))
            if candidate not in orig_set:
                vals.append(candidate)
        return vals

    prefix = col_prof.get("prefix", "SYN-")
    width = int(col_prof.get("width", 5))
    start = int(col_prof.get("start", 1000))
    numeric_only = bool(col_prof.get("numeric_only", False))

    # Offset past max original integer or start at large non-overlapping offset
    offset = start + 500000
    vals = []
    counter = 0
    while len(vals) < n_rows:
        num = offset + counter
        counter += 1
        candidate = num if numeric_only else f"{prefix}{num:0{max(width, 1)}d}"
        if str(candidate) not in orig_set:
            vals.append(candidate)
    return vals


def _generate_person_names(
    n_rows: int,
    py_rng: random.Random,
    orig_df: pd.DataFrame,
    active_cols: list[str],
    effective_type: dict[str, str],
) -> list[tuple[str, str]]:
    existing_names: set[str] = set()
    for col in active_cols:
        if effective_type.get(col) in {"full_name", "first_name", "last_name"}:
            existing_names.update(orig_df[col].dropna().astype(str).str.lower().tolist())

    names: list[tuple[str, str]] = []
    used_names: set[str] = set()
    for _ in range(n_rows):
        fn, ln = py_rng.choice(FIRST_NAMES), py_rng.choice(LAST_NAMES)
        for _attempt in range(25):
            full_lower = f"{fn} {ln}".lower()
            if full_lower not in existing_names and full_lower not in used_names:
                break
            fn, ln = py_rng.choice(FIRST_NAMES), py_rng.choice(LAST_NAMES)
        used_names.add(f"{fn} {ln}".lower())
        names.append((fn, ln))
    return names


def _generate_pii_column(
    sem_type: str,
    n_rows: int,
    orig_set: set[str],
    synth_names: list[tuple[str, str]],
    py_rng: random.Random,
    col_name: str,
) -> list[str]:
    results: list[str] = []
    used: set[str] = set()

    for i in range(n_rows):
        fn, ln = synth_names[i]
        candidate = _make_pii_candidate(sem_type, fn, ln, i, py_rng, col_name)
        attempts = 0
        while (candidate in orig_set or (sem_type in {"email", "ssn", "phone", "credit_card", "username", "full_name"} and candidate in used)) and attempts < 30:
            attempts += 1
            alt_fn = py_rng.choice(FIRST_NAMES)
            alt_ln = py_rng.choice(LAST_NAMES)
            if sem_type == "full_name" and attempts >= 15:
                mid = chr(65 + py_rng.randint(0, 25))
                candidate = f"{alt_fn} {mid}. {alt_ln}"
            else:
                candidate = _make_pii_candidate(sem_type, alt_fn, alt_ln, i + attempts * 997, py_rng, col_name)
        used.add(candidate)
        results.append(candidate)

    return results


def _make_pii_candidate(
    sem_type: str,
    fn: str,
    ln: str,
    idx: int,
    py_rng: random.Random,
    col_name: str,
) -> str:
    if sem_type == "full_name":
        return f"{fn} {ln}"
    if sem_type == "first_name":
        return fn
    if sem_type == "last_name":
        return ln
    if sem_type == "email":
        tag = py_rng.randint(100, 9999)
        return f"{fn.lower()}.{ln.lower()}.{tag}@{py_rng.choice(EMAIL_DOMAINS)}"
    if sem_type == "username":
        return f"{fn.lower()}_{ln.lower()}{py_rng.randint(10, 999)}"
    if sem_type == "phone":
        # Use 555 / non-real synthetic exchange range where safe while keeping standard format
        return f"+1-{py_rng.randint(200, 899)}-555-{py_rng.randint(1000, 9999)}"
    if sem_type == "ssn":
        # 9xx range is unused by real SSA numbers, keeping exact XXX-XX-XXXX shape
        return f"{py_rng.randint(900, 999)}-{py_rng.randint(10, 99)}-{py_rng.randint(1000, 9999)}"
    if sem_type == "credit_card":
        digits = [4] + [py_rng.randint(0, 9) for _ in range(14)]
        check = _luhn_check_digit(digits)
        digits.append(check)
        s = "".join(str(d) for d in digits)
        return f"{s[:4]}-{s[4:8]}-{s[8:12]}-{s[12:16]}"
    if sem_type == "ipv4":
        # RFC 5737 / RFC 1918 documentation/private-safe synthetic IPs
        prefix = py_rng.choice(["10", "172.16", "192.0.2", "198.51.100", "203.0.113"])
        parts = prefix.split(".")
        while len(parts) < 4:
            parts.append(str(py_rng.randint(1, 254)))
        return ".".join(parts)
    if sem_type == "street_address":
        return f"{py_rng.randint(100, 9899)} {py_rng.choice(STREETS)}"
    if sem_type == "zipcode":
        return f"{py_rng.randint(10001, 99500)}"
    if sem_type == "url":
        slug = hashlib.sha1(f"{col_name}-{idx}-{py_rng.random()}".encode()).hexdigest()[:8]
        return f"https://synthetic.example.org/item/{slug}"
    return f"Synthetic {col_name} #{idx + 1}"


def _luhn_check_digit(digits_15: list[int]) -> int:
    total = 0
    for pos, d in enumerate(reversed(digits_15)):
        if pos % 2 == 0:
            doubled = d * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += d
    return (10 - (total % 10)) % 10


def _apply_nulls(vals: list[Any], null_rate: float, rng: np.random.Generator) -> list[Any]:
    if null_rate <= 0.0:
        return vals
    mask = rng.random(len(vals)) < null_rate
    return [None if m else v for m, v in zip(mask, vals)]
