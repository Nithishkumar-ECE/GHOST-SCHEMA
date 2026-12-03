"""Hybrid regex + heuristic PII and semantic schema detector."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd


PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"),
    "phone": re.compile(r"^(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)\d{3}[\s\-.]?\d{4}$"),
    "ssn": re.compile(r"^\d{3}-\d{2}-\d{4}$"),
    "credit_card": re.compile(r"^(?:\d{4}[\s\-]?){3}\d{4}$"),
    "ipv4": re.compile(r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"),
    "uuid": re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"),
    "url": re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.IGNORECASE),
    "date": re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}:\d{2}.*)?$"),
    "zipcode": re.compile(r"^\d{5}(?:-\d{4})?$"),
    "prefixed_id": re.compile(r"^[A-Za-z]{2,8}[-_]\d{3,10}$"),
}

NAME_HINTS: list[tuple[str, tuple[str, ...], str]] = [
    ("email", ("email", "e_mail", "mail"), "HIGH"),
    ("phone", ("phone", "mobile", "tel", "contact_number"), "HIGH"),
    ("ssn", ("ssn", "social_security", "tax_id", "national_id", "aadhaar", "pan"), "HIGH"),
    ("credit_card", ("card_num", "credit_card", "cc_num", "iban"), "HIGH"),
    ("ipv4", ("ip_address", "ip_addr", "last_login_ip", "client_ip", "_ip"), "HIGH"),
    ("full_name", ("full_name", "patient_name", "customer_name", "admin_name", "user_name", "name"), "HIGH"),
    ("first_name", ("first_name", "fname", "given_name"), "HIGH"),
    ("last_name", ("last_name", "lname", "surname", "family_name"), "HIGH"),
    ("street_address", ("address", "street", "addr"), "HIGH"),
    ("zipcode", ("zip", "zipcode", "zip_code", "postal"), "MEDIUM"),
    ("username", ("username", "handle", "login"), "MEDIUM"),
    ("city", ("city", "town", "municipality"), "LOW"),
]

RISK_BY_TYPE: dict[str, str] = {
    "email": "HIGH",
    "phone": "HIGH",
    "ssn": "HIGH",
    "credit_card": "HIGH",
    "ipv4": "HIGH",
    "full_name": "HIGH",
    "first_name": "HIGH",
    "last_name": "HIGH",
    "street_address": "HIGH",
    "uuid": "MEDIUM",
    "prefixed_id": "MEDIUM",
    "zipcode": "MEDIUM",
    "username": "MEDIUM",
    "url": "MEDIUM",
    "city": "LOW",
    "date": "LOW",
    "boolean": "NONE",
    "numeric": "NONE",
    "categorical": "NONE",
    "text": "NONE",
}

DEFAULT_ACTION_BY_TYPE: dict[str, str] = {
    "email": "synthesize_pii",
    "phone": "synthesize_pii",
    "ssn": "synthesize_pii",
    "credit_card": "synthesize_pii",
    "ipv4": "synthesize_pii",
    "full_name": "synthesize_pii",
    "first_name": "synthesize_pii",
    "last_name": "synthesize_pii",
    "street_address": "synthesize_pii",
    "zipcode": "synthesize_pii",
    "username": "synthesize_pii",
    "url": "synthesize_pii",
    "uuid": "synthesize_id",
    "prefixed_id": "synthesize_id",
    "city": "preserve_distribution",
    "date": "preserve_distribution",
    "boolean": "preserve_distribution",
    "numeric": "preserve_distribution",
    "categorical": "preserve_distribution",
    "text": "synthesize_pii",
}


@dataclass
class ColumnDetection:
    name: str
    semantic_type: str
    dtype_family: str
    pii_risk: str
    confidence: float
    null_rate: float
    unique_count: int
    unique_ratio: float
    recommended_action: str
    is_foreign_key: bool
    foreign_key_ref: str | None
    sample_masked: list[str]
    detection_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mask_value(value: Any, semantic_type: str) -> str:
    """Return a privacy-safe masked string preview of a cell value."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "<null>"
    text = str(value)
    if semantic_type == "email" and "@" in text:
        local, domain = text.split("@", 1)
        head = local[:2] if len(local) >= 2 else local[:1]
        return f"{head}***@{domain}"
    if semantic_type in {"phone", "ssn", "credit_card"}:
        tail = text[-4:] if len(text) >= 4 else text
        return f"***-***-{tail}"
    if semantic_type == "ipv4" and "." in text:
        parts = text.split(".")
        return f"{parts[0]}.{parts[1]}.***.***"
    if semantic_type in {"full_name", "first_name", "last_name", "street_address", "username"}:
        tokens = text.split()
        masked_tokens = [f"{t[0]}{'*' * max(2, min(5, len(t) - 1))}" for t in tokens if t]
        return " ".join(masked_tokens) if masked_tokens else "***"
    if semantic_type == "zipcode" and len(text) >= 3:
        return f"{text[:2]}***"
    if len(text) > 28:
        return f"{text[:25]}..."
    return text


def detect_table_schema(
    df: pd.DataFrame,
    foreign_keys: list[dict[str, str]] | None = None,
) -> list[ColumnDetection]:
    """Inspect every column of a DataFrame for PII risk, semantic type, and recommended action."""
    fk_map = {fk["column"]: f"{fk['ref_table']}.{fk['ref_column']}" for fk in (foreign_keys or [])}
    results: list[ColumnDetection] = []
    n_rows = max(len(df), 1)

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_rate = round(null_count / n_rows, 4)
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        unique_ratio = round(unique_count / max(len(non_null), 1), 4)

        is_fk = col in fk_map
        fk_ref = fk_map.get(col)

        semantic_type, dtype_family, confidence, reason = _classify_column(
            col_name=str(col),
            series=series,
            non_null=non_null,
            unique_ratio=unique_ratio,
        )

        pii_risk = RISK_BY_TYPE.get(semantic_type, "NONE")
        action = "foreign_key" if is_fk else DEFAULT_ACTION_BY_TYPE.get(semantic_type, "preserve_distribution")
        if is_fk and pii_risk == "NONE":
            pii_risk = "LOW"

        samples = [mask_value(v, semantic_type) for v in non_null.head(3).tolist()]

        results.append(
            ColumnDetection(
                name=str(col),
                semantic_type=semantic_type,
                dtype_family=dtype_family,
                pii_risk=pii_risk,
                confidence=round(confidence, 2),
                null_rate=null_rate,
                unique_count=unique_count,
                unique_ratio=unique_ratio,
                recommended_action=action,
                is_foreign_key=is_fk,
                foreign_key_ref=fk_ref,
                sample_masked=samples,
                detection_reason=reason,
            )
        )

    return results


def _classify_column(
    col_name: str,
    series: pd.Series,
    non_null: pd.Series,
    unique_ratio: float,
) -> tuple[str, str, float, str]:
    lower_name = col_name.strip().lower()

    if len(non_null) == 0:
        return "categorical", "string", 0.5, "Column contains only null values"

    # Check boolean / binary columns first
    unique_vals = set(non_null.unique().tolist())
    if pd.api.types.is_bool_dtype(series) or (
        unique_vals.issubset({0, 1, True, False, "true", "false", "True", "False"}) and len(unique_vals) <= 2
    ):
        return "boolean", "boolean", 0.96, "Binary 0/1 or True/False values"

    # String-based pattern inspection
    sample_strs = non_null.astype(str).str.strip().head(200)
    pattern_scores: dict[str, float] = {}
    for p_name, regex in PATTERNS.items():
        matches = sample_strs.apply(lambda s: bool(regex.match(s))).mean()
        if matches >= 0.65:
            pattern_scores[p_name] = float(matches)

    if pattern_scores:
        # Prioritize more specific patterns over generic ones like zipcode/prefixed_id
        priority = ["email", "ssn", "credit_card", "uuid", "ipv4", "url", "phone", "date", "prefixed_id", "zipcode"]
        for p_name in priority:
            if p_name in pattern_scores:
                # Guard zipcode against plain 5-digit numeric IDs or prices unless column name hints zip/postal
                if p_name == "zipcode" and not any(k in lower_name for k in ("zip", "postal")):
                    continue
                family = "datetime" if p_name == "date" else "string"
                return p_name, family, pattern_scores[p_name], f"Regex pattern match ({int(pattern_scores[p_name] * 100)}%)"

    # Numeric check before name hints (except explicit IDs / zipcodes)
    if pd.api.types.is_numeric_dtype(series):
        if any(k in lower_name for k in ("zip", "postal")) and non_null.astype(str).str.len().between(4, 10).mean() > 0.8:
            return "zipcode", "string", 0.88, "Column name + 4-10 digit postal format"
        if lower_name.endswith("_id") or lower_name == "id":
            if unique_ratio > 0.85:
                return "prefixed_id", "numeric", 0.85, "High-uniqueness numeric identifier"
        return "numeric", "numeric", 0.98, "Numeric dtype"

    # Try parsing strings as numeric if mostly numeric
    coerced = pd.to_numeric(sample_strs, errors="coerce")
    if coerced.notna().mean() > 0.92:
        return "numeric", "numeric", 0.90, "Numeric values stored as strings"

    # Name heuristic match for string PII (names, addresses, etc.)
    for sem_type, keywords, _ in NAME_HINTS:
        if any(kw in lower_name for kw in keywords):
            # Avoid classifying short low-cardinality enum like "status" or "tier"
            if sem_type in {"full_name", "first_name", "last_name"} and unique_ratio < 0.05 and len(non_null) > 30:
                continue
            return sem_type, "string", 0.86, f"Column name heuristic matched '{sem_type}'"

    # Heuristic for multi-word human names even without an explicit column hint
    if unique_ratio > 0.25 and sample_strs.apply(lambda s: bool(re.match(r"^[A-Z][a-z]+ [A-Z][a-z]+$", s))).mean() > 0.7:
        return "full_name", "string", 0.82, "Capitalized two-word name pattern"

    # Decide between categorical and free text
    avg_len = float(sample_strs.str.len().mean())
    if unique_ratio <= 0.45 or len(unique_vals) <= 40:
        return "categorical", "string", 0.90, f"Low-to-medium cardinality ({len(unique_vals)} categories)"
    if avg_len > 36:
        return "text", "string", 0.78, "High-cardinality long text"
    return "categorical", "string", 0.72, "Discrete string values"
