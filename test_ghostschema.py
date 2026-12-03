"""Automated unit, integration, and API tests for GhostSchema."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app import app
from ghostschema.cli import main as cli_main
from ghostschema.evaluator import evaluate_all_tables
from ghostschema.io_loader import build_sample_dataset, export_tables_bytes, load_dataset_bytes
from ghostschema.pii_detector import detect_table_schema
from ghostschema.profiler import profile_table
from ghostschema.synthesizer import synthesize_all_tables


class GhostSchemaCoreTests(unittest.TestCase):
    def test_pii_detection_on_fintech_sample(self) -> None:
        tables, fks = build_sample_dataset("fintech_customers")
        cust_dets = {d.name: d for d in detect_table_schema(tables["customers"])}
        tx_dets = {d.name: d for d in detect_table_schema(tables["transactions"], fks["transactions"])}

        self.assertEqual(cust_dets["email"].semantic_type, "email")
        self.assertEqual(cust_dets["email"].pii_risk, "HIGH")
        self.assertEqual(cust_dets["phone_number"].semantic_type, "phone")
        self.assertEqual(cust_dets["ssn"].semantic_type, "ssn")
        self.assertEqual(cust_dets["full_name"].semantic_type, "full_name")
        self.assertEqual(cust_dets["annual_income"].semantic_type, "numeric")
        self.assertTrue(tx_dets["customer_id"].is_foreign_key)
        self.assertEqual(tx_dets["customer_id"].recommended_action, "foreign_key")

    def test_zero_pii_leak_and_referential_integrity(self) -> None:
        tables, fks = build_sample_dataset("fintech_customers")
        dets = {name: detect_table_schema(df, fks.get(name, [])) for name, df in tables.items()}
        profs = {name: profile_table(df, dets[name]) for name, df in tables.items()}

        synth = synthesize_all_tables(
            tables=tables,
            detections_by_table=dets,
            profiles_by_table=profs,
            foreign_keys=fks,
            scale_factor=1.2,
            privacy_noise=0.25,
            seed=99,
        )

        self.assertEqual(len(synth["customers"]), 300)
        self.assertEqual(len(synth["transactions"]), 720)

        # Foreign keys in synthesized transactions must all exist in synthesized customers
        valid_cids = set(synth["customers"]["customer_id"].tolist())
        tx_cids = set(synth["transactions"]["customer_id"].tolist())
        self.assertTrue(tx_cids.issubset(valid_cids))

        # Verify evaluation scores and 0 leaked PII
        ev = evaluate_all_tables(tables, synth, dets)
        self.assertGreaterEqual(ev["overall_privacy_score"], 97.0)
        self.assertGreaterEqual(ev["overall_fidelity_score"], 75.0)
        self.assertEqual(ev["tables"]["customers"]["summary"]["privacy_score"], 100.0)
        self.assertTrue(ev["tables"]["customers"]["summary"]["pii_zero_leak"])
        self.assertTrue(ev["tables"]["transactions"]["summary"]["pii_zero_leak"])

    def test_correlation_preservation_and_overrides(self) -> None:
        tables, _ = build_sample_dataset("saas_churn")
        dets = {"saas_accounts": detect_table_schema(tables["saas_accounts"])}
        profs = {"saas_accounts": profile_table(tables["saas_accounts"], dets["saas_accounts"])}

        overrides = {
            "saas_accounts": {
                "last_login_ip": {"action": "drop"},
                "admin_email": {"action": "mask_redact"},
            }
        }
        synth = synthesize_all_tables(
            tables=tables,
            detections_by_table=dets,
            profiles_by_table=profs,
            scale_factor=1.0,
            privacy_noise=0.15,
            preserve_correlations=True,
            seed=7,
            column_overrides=overrides,
        )
        df_s = synth["saas_accounts"]
        self.assertNotIn("last_login_ip", df_s.columns)
        self.assertTrue(df_s["admin_email"].astype(str).str.contains(r"\*\*\*@").all())

        # active_seats and mrr_usd should remain positively correlated
        corr = df_s["active_seats"].corr(df_s["mrr_usd"])
        self.assertGreater(corr, 0.70)

    def test_sqlite_roundtrip_foreign_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "company.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT, age INTEGER)")
            conn.execute(
                "CREATE TABLE notes (note_id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id), score REAL)"
            )
            for i in range(1, 31):
                conn.execute("INSERT INTO users VALUES (?, ?, ?)", (f"U-{100+i}", f"user{i}@corp.com", 20 + i))
                conn.execute("INSERT INTO notes VALUES (?, ?, ?)", (f"N-{500+i}", f"U-{100+i}", 50.0 + i * 1.2))
            conn.commit()
            conn.close()

            tables, fks = load_dataset_bytes(db_path.read_bytes(), db_path.name)
            self.assertIn("users", tables)
            self.assertIn("notes", tables)
            self.assertEqual(fks["notes"][0]["ref_table"], "users")

            sqlite_bytes, _, _ = export_tables_bytes(tables, "sqlite")
            reloaded, _ = load_dataset_bytes(sqlite_bytes, "out.sqlite")
            self.assertEqual(len(reloaded["users"]), 30)
            self.assertEqual(len(reloaded["notes"]), 30)


class GhostSchemaApiAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_full_api_workflow_sample_and_export(self) -> None:
        r_index = self.client.get("/")
        self.assertEqual(r_index.status_code, 200)
        self.assertIn("GhostSchema", r_index.text)

        r_css = self.client.get("/static/styles.css")
        self.assertEqual(r_css.status_code, 200)

        r_js = self.client.get("/static/app.js")
        self.assertEqual(r_js.status_code, 200)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)

        r_samples = self.client.get("/api/samples")
        self.assertEqual(r_samples.status_code, 200)
        self.assertGreaterEqual(len(r_samples.json()["samples"]), 3)

        r_load = self.client.post("/api/load-sample", json={"sample_id": "healthcare_visits"})
        self.assertEqual(r_load.status_code, 200)
        load_data = r_load.json()
        sid = load_data["session_id"]

        r_synth = self.client.post(
            "/api/synthesize",
            json={
                "session_id": sid,
                "scale_factor": 1.0,
                "privacy_noise": 0.25,
                "preserve_correlations": True,
                "seed": 42,
            },
        )
        self.assertEqual(r_synth.status_code, 200)
        ev = r_synth.json()["evaluation"]
        self.assertEqual(ev["overall_privacy_score"], 100.0)
        self.assertGreater(ev["overall_fidelity_score"], 75.0)

        r_csv = self.client.get(f"/api/export/{sid}/csv")
        self.assertEqual(r_csv.status_code, 200)
        df_csv = pd.read_csv(io.BytesIO(r_csv.content))
        self.assertEqual(len(df_csv), 300)

        r_json = self.client.get(f"/api/export/{sid}/json")
        self.assertEqual(r_json.status_code, 200)
        self.assertEqual(len(json.loads(r_json.content)), 300)

        r_sqlite = self.client.get(f"/api/export/{sid}/sqlite")
        self.assertEqual(r_sqlite.status_code, 200)
        self.assertGreater(len(r_sqlite.content), 1024)

        r_rep = self.client.get(f"/api/report/{sid}")
        self.assertEqual(r_rep.status_code, 200)
        self.assertIn("overall_privacy_score", r_rep.json())

    def test_csv_upload_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "employees.csv"
            out_path = Path(tmp) / "employees_twin.csv"
            rep_path = Path(tmp) / "audit.json"
            df = pd.DataFrame(
                {
                    "emp_id": [f"EMP-{100+i}" for i in range(40)],
                    "full_name": [f"Person{i} Alpha" for i in range(40)],
                    "email": [f"p{i}@company.com" for i in range(40)],
                    "department": ["Eng" if i % 2 == 0 else "Sales" for i in range(40)],
                    "salary": [70000 + i * 1200 for i in range(40)],
                }
            )
            df.to_csv(csv_path, index=False)

            # Upload via API
            with csv_path.open("rb") as fh:
                res = self.client.post("/api/upload", files={"file": ("employees.csv", fh, "text/csv")})
            self.assertEqual(res.status_code, 200)
            self.assertIn("employees", res.json()["tables"])

            # Run CLI synthesize
            rc = cli_main(
                [
                    "synthesize",
                    str(csv_path),
                    "-o",
                    str(out_path),
                    "--scale",
                    "1.5",
                    "--report",
                    str(rep_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertTrue(rep_path.exists())
            out_df = pd.read_csv(out_path)
            self.assertEqual(len(out_df), 60)
            self.assertEqual(set(out_df["email"]).intersection(set(df["email"])), set())


if __name__ == "__main__":
    unittest.main()
