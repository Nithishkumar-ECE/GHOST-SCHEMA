"""Dataset loading, export, and built-in realistic sample datasets."""

from __future__ import annotations

import io
import json
import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".json", ".db", ".sqlite", ".sqlite3"}


def load_dataset_bytes(
    content: bytes,
    filename: str,
    table_name: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, str]]]]:
    """Load CSV, JSON, or SQLite bytes into a mapping of table_name -> DataFrame.

    Also returns foreign-key relationships discovered in SQLite schemas:
    {child_table: [{"column": fk_col, "ref_table": parent_table, "ref_column": pk_col}]}.
    """
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem or "dataset"

    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(content))
        return {stem: df}, {}

    if ext == ".json":
        text = content.decode("utf-8")
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return {stem: pd.DataFrame(parsed)}, {}
        if isinstance(parsed, dict):
            # Support either {"tables": {...}} or {"table_name": [records...]} or single record list
            if all(isinstance(v, list) for v in parsed.values()) and parsed:
                tables = {k: pd.DataFrame(v) for k, v in parsed.items()}
                return tables, {}
            return {stem: pd.DataFrame([parsed])}, {}
        raise ValueError("JSON file must contain an array of records or a mapping of table arrays.")

    if ext in {".db", ".sqlite", ".sqlite3"}:
        return _load_sqlite_bytes(content, table_name=table_name)

    raise ValueError(f"Unsupported file type '{ext}'. Supported: CSV, JSON, SQLite (.db/.sqlite).")


def _load_sqlite_bytes(
    content: bytes,
    table_name: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, str]]]]:
    """Read tables and foreign-key metadata from an uploaded SQLite binary."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            all_tables = [row[0] for row in cursor.fetchall()]
            if not all_tables:
                raise ValueError("SQLite database contains no user tables.")

            selected = [table_name] if table_name and table_name in all_tables else all_tables
            tables: dict[str, pd.DataFrame] = {}
            foreign_keys: dict[str, list[dict[str, str]]] = {}

            for tbl in selected:
                tables[tbl] = pd.read_sql_query(f'SELECT * FROM "{tbl}"', conn)
                fk_rows = conn.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall()
                if fk_rows:
                    foreign_keys[tbl] = [
                        {"column": r[3], "ref_table": r[2], "ref_column": r[4]}
                        for r in fk_rows
                        if r[2] in selected
                    ]
            return tables, foreign_keys
        finally:
            conn.close()
    finally:
        tmp_path.unlink(missing_ok=True)


def export_tables_bytes(
    tables: dict[str, pd.DataFrame],
    fmt: str,
    primary_table: str | None = None,
) -> tuple[bytes, str, str]:
    """Serialize synthesized tables to csv, json, or sqlite bytes.

    Returns (payload_bytes, media_type, file_extension).
    """
    fmt = fmt.lower().strip()
    if not tables:
        raise ValueError("No tables available to export.")

    main_name = primary_table if primary_table in tables else next(iter(tables))
    main_df = tables[main_name]

    if fmt == "csv":
        return main_df.to_csv(index=False).encode("utf-8"), "text/csv", "csv"

    if fmt == "json":
        if len(tables) == 1:
            payload = main_df.to_json(orient="records", indent=2, date_format="iso")
        else:
            obj = {
                name: json.loads(df.to_json(orient="records", date_format="iso"))
                for name, df in tables.items()
            }
            payload = json.dumps(obj, indent=2)
        return payload.encode("utf-8"), "application/json", "json"

    if fmt in {"sqlite", "db"}:
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            conn = sqlite3.connect(str(tmp_path))
            try:
                for name, df in tables.items():
                    df.to_sql(name, conn, if_exists="replace", index=False)
                conn.commit()
            finally:
                conn.close()
            data = tmp_path.read_bytes()
            return data, "application/x-sqlite3", "sqlite"
        finally:
            tmp_path.unlink(missing_ok=True)

    raise ValueError(f"Unsupported export format '{fmt}'. Use csv, json, or sqlite.")


def list_sample_datasets() -> list[dict[str, Any]]:
    """Return metadata for built-in demo datasets."""
    return [
        {
            "id": "fintech_customers",
            "name": "FinTech Users & Transactions",
            "description": "Multi-table relational dataset (customers + orders) with correlated income, spend, tiers, and high-risk PII.",
            "rows_hint": "250 customers, 600 orders",
            "tags": ["Multi-Table", "PII Heavy", "Correlated"],
        },
        {
            "id": "healthcare_visits",
            "name": "Healthcare Patient Visits",
            "description": "Clinical records with patient demographics, SSN/MRN identifiers, diagnoses, vitals, and billing amounts.",
            "rows_hint": "300 records",
            "tags": ["HIPAA-style PII", "Skewed Billing", "Mixed Types"],
        },
        {
            "id": "saas_churn",
            "name": "SaaS Subscription Telemetry",
            "description": "B2B customer accounts with admin emails, IP addresses, seat counts, MRR, and churn outcomes.",
            "rows_hint": "280 accounts",
            "tags": ["Correlations", "Network PII", "SaaS Metrics"],
        },
    ]


def build_sample_dataset(
    sample_id: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, str]]]]:
    """Generate deterministic realistic sample datasets for immediate local exploration."""
    rng = random.Random(42)

    if sample_id == "fintech_customers":
        first_names = [
            "Aarav", "Priya", "Liam", "Sophia", "Noah", "Ananya", "Ethan", "Maya",
            "Rohan", "Elena", "Lucas", "Zara", "Kabir", "Chloe", "Dev", "Hannah",
        ]
        last_names = [
            "Sharma", "Patel", "Walker", "Chen", "Nair", "Brooks", "Mehta", "Rivera",
            "Kapoor", "Bennett", "Verma", "Foster", "Iyer", "Hayes", "Reddy", "Kim",
        ]
        tiers = ["Basic", "Plus", "Metal", "Private"]
        tier_weights = [0.45, 0.30, 0.18, 0.07]
        cities = ["Bengaluru", "Mumbai", "Austin", "Seattle", "London", "Toronto"]
        domains = ["gmail.com", "outlook.com", "proton.me", "finmail.io"]

        customers = []
        for idx in range(1, 251):
            fn = rng.choice(first_names)
            ln = rng.choice(last_names)
            tier = rng.choices(tiers, weights=tier_weights, k=1)[0]
            age = int(max(19, min(74, rng.gauss(35 if tier == "Basic" else 42, 9.5))))
            base_income = {
                "Basic": 48000,
                "Plus": 78000,
                "Metal": 125000,
                "Private": 215000,
            }[tier]
            income = round(max(22000, rng.gauss(base_income + (age - 30) * 950, base_income * 0.22)), 2)
            credit_score = int(max(520, min(850, 610 + (income / 2500) + rng.gauss(0, 35))))
            cid = f"CUST-{1000 + idx}"
            email = f"{fn.lower()}.{ln.lower()}{idx}@{rng.choice(domains)}"
            phone = f"+1-{rng.randint(201, 989)}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
            ssn = f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
            customers.append(
                {
                    "customer_id": cid,
                    "full_name": f"{fn} {ln}",
                    "email": email,
                    "phone_number": phone,
                    "ssn": ssn,
                    "city": rng.choice(cities),
                    "account_tier": tier,
                    "age": age,
                    "annual_income": income,
                    "credit_score": credit_score,
                    "signup_date": f"202{rng.randint(1, 5)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                }
            )

        cust_df = pd.DataFrame(customers)
        tier_map = dict(zip(cust_df["customer_id"], cust_df["account_tier"]))
        categories = ["Cloud", "Travel", "Dining", "Software", "Groceries"]
        orders = []
        for oid in range(1, 601):
            cust_id = rng.choice(customers)["customer_id"]
            tier = tier_map[cust_id]
            tier_mult = {"Basic": 1.0, "Plus": 1.7, "Metal": 2.8, "Private": 5.0}[tier]
            items_count = rng.randint(1, 6)
            amount = round(max(8.5, rng.lognormvariate(3.3, 0.55) * tier_mult * (0.7 + 0.2 * items_count)), 2)
            orders.append(
                {
                    "transaction_id": f"TXN-{50000 + oid}",
                    "customer_id": cust_id,
                    "merchant_category": rng.choice(categories),
                    "items_count": items_count,
                    "amount_usd": amount,
                    "is_flagged": 1 if (amount > 950 and rng.random() < 0.35) else 0,
                    "tx_date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                }
            )
        orders_df = pd.DataFrame(orders)
        fks = {
            "transactions": [
                {"column": "customer_id", "ref_table": "customers", "ref_column": "customer_id"}
            ]
        }
        return {"customers": cust_df, "transactions": orders_df}, fks

    if sample_id == "healthcare_visits":
        first_names = ["Olivia", "Vikram", "Emma", "Arjun", "Ava", "Nikhil", "Grace", "Daniel"]
        last_names = ["Miller", "Rao", "Davis", "Gupta", "Wilson", "Joshi", "Clark", "Adams"]
        departments = ["Cardiology", "Orthopedics", "General Care", "Neurology", "Dermatology"]
        dept_weights = [0.22, 0.18, 0.35, 0.10, 0.15]
        insurance = ["Gold PPO", "Silver HMO", "Medicare", "Self-Pay"]
        records = []
        for i in range(1, 301):
            fn = rng.choice(first_names)
            ln = rng.choice(last_names)
            dept = rng.choices(departments, weights=dept_weights, k=1)[0]
            age = int(max(5, min(92, rng.gauss(48 if dept != "Cardiology" else 61, 16))))
            systolic = int(max(92, min(190, 108 + age * 0.42 + rng.gauss(0, 11))))
            base_bill = {
                "General Care": 240,
                "Dermatology": 340,
                "Orthopedics": 1150,
                "Cardiology": 1850,
                "Neurology": 2200,
            }[dept]
            bill = round(max(75, rng.lognormvariate(0.0, 0.42) * base_bill), 2)
            records.append(
                {
                    "patient_mrn": f"MRN-{800000 + i}",
                    "patient_name": f"{fn} {ln}",
                    "contact_email": f"{fn.lower()}.{ln.lower()}{i}@healthnet.org",
                    "phone": f"+1-{rng.randint(200, 989)}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
                    "ssn": f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
                    "zip_code": f"{rng.randint(10001, 99500)}",
                    "age": age,
                    "systolic_bp": systolic,
                    "department": dept,
                    "insurance_plan": rng.choice(insurance),
                    "visit_cost_usd": bill,
                    "visit_date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                }
            )
        return {"patient_visits": pd.DataFrame(records)}, {}

    if sample_id == "saas_churn":
        plans = ["Starter", "Growth", "Enterprise"]
        plan_weights = [0.50, 0.34, 0.16]
        regions = ["us-east", "eu-west", "ap-south", "us-west"]
        rows = []
        for i in range(1, 281):
            plan = rng.choices(plans, weights=plan_weights, k=1)[0]
            seats = {
                "Starter": rng.randint(1, 8),
                "Growth": rng.randint(6, 35),
                "Enterprise": rng.randint(30, 220),
            }[plan]
            unit_price = {"Starter": 19, "Growth": 39, "Enterprise": 65}[plan]
            mrr = round(seats * unit_price * rng.uniform(0.88, 1.12), 2)
            weekly_active_pct = round(max(5.0, min(100.0, rng.gauss(68 if plan != "Starter" else 52, 20))), 1)
            churned = 1 if (weekly_active_pct < 38 and rng.random() < 0.68) or rng.random() < 0.08 else 0
            ip = f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
            rows.append(
                {
                    "account_id": f"ACC-{3000 + i}",
                    "admin_name": f"{rng.choice(['Alex', 'Meera', 'Jordan', 'Kiran', 'Sam', 'Taylor'])} {rng.choice(['Lee', 'Singh', 'Keller', 'Vance', 'Shah'])}",
                    "admin_email": f"admin{i}@company{rng.randint(10, 99)}.io",
                    "last_login_ip": ip,
                    "plan_tier": plan,
                    "region": rng.choice(regions),
                    "active_seats": seats,
                    "mrr_usd": mrr,
                    "weekly_active_pct": weekly_active_pct,
                    "churned": churned,
                }
            )
        return {"saas_accounts": pd.DataFrame(rows)}, {}

    raise ValueError(f"Unknown sample dataset '{sample_id}'.")
