# GhostSchema — Local-First Privacy Vault & Synthetic Data Twin Generator

**GhostSchema** is a 100% local-first data privacy and synthetic data generation studio. It ingests sensitive **CSV**, **JSON**, or **SQLite** datasets offline, automatically audits columns for PII and relational foreign keys, models statistical distributions and multi-column correlations, and produces a privacy-verified **Synthetic Data Twin** with visual accuracy comparisons.

---

## Why GhostSchema?

Teams frequently need production-like data for development, QA testing, demos, and analytics—but cannot share real customer records due to privacy regulations (GDPR, HIPAA, DPDP) and security risk. Naive masking or random strings break realistic edge cases, column correlations, and database foreign keys.

GhostSchema solves this completely offline on your machine:
- **Zero cloud/API egress** — raw data never leaves `localhost`.
- **Realistic statistics** — preserves numeric histograms, category shares, conditional dependencies, and numeric correlations.
- **Zero-overlap PII** — replaces real names, emails, phones, SSNs, IPs, and IDs with format-preserving fake identities guaranteed not to collide with original records.

---

## Key Features

- **Hybrid PII & Schema Audit (`pii_detector.py`)**
  - Detects `email`, `phone`, `ssn`, `credit_card`, `ipv4`, `uuid`, `url`, `zipcode`, `prefixed_id`, `full_name`, `first_name`, `last_name`, `street_address`, `username`, `city`, `date`, `boolean`, `numeric`, `categorical`, and `text`.
  - Assigns PII risk levels (`HIGH`, `MEDIUM`, `LOW`, `NONE`) and masks sensitive cell previews automatically.
  - Supports per-column overrides: `synthesize_pii`, `preserve_distribution`, `synthesize_id`, `foreign_key`, `mask_redact`, or `drop`.

- **Correlation-Preserving Gaussian Copula (`profiler.py` & `synthesizer.py`)**
  - Computes Spearman rank correlation matrices (projected to positive semi-definite) and conditional category-to-numeric/categorical profiles.
  - Uses Gaussian Copula sampling + empirical quantile interpolation + calibrated privacy noise so multi-column relationships (e.g., `account_tier` → `annual_income` → `credit_score`) stay intact.

- **Multi-Table Referential Integrity (`io_loader.py` & `synthesizer.py`)**
  - Automatically discovers SQLite foreign keys (`PRAGMA foreign_key_list`) and synthesizes tables in topological order so child foreign keys always reference valid synthesized parent IDs.

- **Privacy & Fidelity Verification (`evaluator.py`)**
  - **Fidelity Metrics:** Jensen-Shannon distribution similarity for numeric histograms, Total Variation similarity for categorical columns, and Spearman correlation matrix match.
  - **Privacy Metrics:** Exact PII value overlap audit (`0` leaked values) and Nearest-Neighbor Distance to Closest Record (**DCR**) in standardized feature space.

- **Interactive Web Studio & Scriptable CLI**
  - FastAPI backend + offline dark-mode dashboard UI (`static/`) with real-vs-synthetic charts, correlation heatmaps, side-by-side record inspector, and 1-click export to **CSV**, **JSON**, **SQLite**, and **Privacy Audit JSON**.
  - Built-in CLI (`python -m ghostschema`) for scanning and synthesizing datasets in terminal workflows or CI pipelines.

---

## Project Structure

```text
├── app.py                        # FastAPI server & REST endpoints
├── ghostschema/
│   ├── __init__.py
│   ├── __main__.py               # Module entrypoint (`python -m ghostschema`)
│   ├── cli.py                    # CLI (`scan` and `synthesize`)
│   ├── io_loader.py              # CSV / JSON / SQLite loader, exporter & sample generator
│   ├── pii_detector.py           # Hybrid regex + heuristic PII & schema detector
│   ├── profiler.py               # Marginal, conditional & Spearman correlation profiler
│   ├── synthesizer.py            # Gaussian copula & zero-overlap synthetic twin generator
│   └── evaluator.py              # Fidelity, correlation, PII overlap & DCR evaluator
├── static/
│   ├── index.html                # Web Studio UI
│   ├── styles.css                # Styling
│   └── app.js                    # Interactive client logic & charts
├── samples/
│   ├── fintech_customers.sqlite  # Multi-table SQLite sample with foreign keys
│   ├── healthcare_visits.csv     # Sample clinical visits CSV
│   └── saas_churn.json           # Sample SaaS telemetry JSON
└── tests/
    └── test_ghostschema.py       # Unit, integration, CLI & FastAPI TestClient suite
```

---

## Tech Stack

- **Backend & API:** Python 3.11+, FastAPI, Uvicorn, Pydantic
- **Data & Statistics:** Pandas, NumPy, SciPy, SQLite (`sqlite3`)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (zero external CDN dependencies)
- **Testing:** `unittest` + FastAPI `TestClient`

---

## Getting Started

### 1. Prerequisites
Ensure Python 3.11+ is installed along with:
```bash
pip install fastapi uvicorn python-multipart pandas numpy scipy pydantic httpx
```

### 2. Run the Web Studio
```bash
python app.py
```
Open **`http://127.0.0.1:8000`** in your browser.

From the UI you can:
1. Drag and drop any `.csv`, `.json`, or `.sqlite`/`.db` file (or try the files in `samples/` or the 3 built-in sample buttons).
2. Review detected PII risks and customize per-column synthesis rules.
3. Adjust **Output Scale Factor** (`0.5x`–`5.0x`), **Privacy Noise** (`0.0`–`1.0`), **Gaussian Copula** toggle, and **Seed**.
4. Generate the twin, inspect side-by-side distribution charts and correlation heatmaps, and export **CSV**, **JSON**, **SQLite**, or **Audit Report (.json)**.

---

## CLI Usage

### Scan a dataset for PII & schema
```bash
python -m ghostschema scan samples/healthcare_visits.csv
```

### Synthesize a twin dataset + audit report
```bash
python -m ghostschema synthesize samples/healthcare_visits.csv -o twin_visits.csv --scale 2.0 --noise 0.25 --seed 42 --report audit.json
```

Supported output formats for `-o`: `.csv`, `.json`, `.sqlite` / `.db`.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the GhostSchema Web Studio UI |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/samples` | Lists built-in demo datasets |
| `POST` | `/api/load-sample` | Loads & profiles a built-in sample dataset |
| `POST` | `/api/upload` | Uploads & profiles a `.csv`, `.json`, or `.sqlite` file |
| `POST` | `/api/synthesize` | Generates a synthetic twin and runs privacy/fidelity evaluation |
| `GET` | `/api/export/{session_id}/{fmt}` | Downloads synthesized data (`csv`, `json`, or `sqlite`) |
| `GET` | `/api/report/{session_id}` | Downloads the JSON privacy & fidelity audit report |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
