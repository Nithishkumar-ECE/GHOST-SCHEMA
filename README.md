# GhostSchema — Local-First Privacy Vault & Synthetic Data Twin Generator

GhostSchema ingests sensitive CSV, JSON, or SQLite datasets **100% locally**, detects PII and relational foreign keys, profiles statistical distributions and multi-column correlations, and generates a privacy-verified **Synthetic Data Twin** with visual accuracy comparisons.

## Features
- **Hybrid PII & Schema Audit**: Automatically classifies `email`, `phone`, `ssn`, `credit_card`, `ipv4`, `uuid`, `full_name`, `zipcode`, `prefixed_id`, `date`, `boolean`, `numeric`, and `categorical` fields with risk badges (`HIGH`, `MEDIUM`, `LOW`, `NONE`) and masked previews.
- **Correlation-Preserving Gaussian Copula**: Models numeric rank correlations + categorical conditioning so synthetic twins preserve realistic relationships (e.g., `account_tier` → `annual_income` → `credit_score`).
- **Multi-Table Referential Integrity**: Automatically detects SQLite foreign keys and synthesizes parent tables before child tables so child foreign keys always point to valid synthetic parent IDs.
- **Zero-Overlap Privacy Guarantee**: Verifies 0% overlap on sensitive PII columns and computes Nearest-Neighbor Distance to Closest Record (DCR).
- **Web Studio + CLI**: Interactive dark-mode studio UI and a scriptable CLI (`python -m ghostschema`).

## Quick Start

### 1. Run the Web Studio
```powershell
python app.py
```
Then open `http://127.0.0.1:8000` in your browser.

### 2. Use the CLI
```powershell
# Scan a file for PII & schema
python -m ghostschema scan data.csv

# Synthesize a 2x twin and write an audit report
python -m ghostschema synthesize data.csv -o twin.csv --scale 2.0 --noise 0.25 --report audit.json
```

### 3. Run Tests
```powershell
python -m unittest discover -s tests -v
```
