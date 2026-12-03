"""FastAPI backend for GhostSchema — Local-First Privacy Vault & Synthetic Twin Studio."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ghostschema.evaluator import evaluate_all_tables
from ghostschema.io_loader import (
    build_sample_dataset,
    export_tables_bytes,
    list_sample_datasets,
    load_dataset_bytes,
)
from ghostschema.pii_detector import ColumnDetection, detect_table_schema
from ghostschema.profiler import profile_table
from ghostschema.synthesizer import synthesize_all_tables


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="GhostSchema",
    description="Local-First Privacy Vault & Synthetic Data Twin Generator",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory local session vault (never leaves localhost)
SESSIONS: dict[str, dict[str, Any]] = {}


class SampleLoadRequest(BaseModel):
    sample_id: str


class SynthesizeRequest(BaseModel):
    session_id: str
    scale_factor: float = Field(default=1.0, ge=0.1, le=20.0)
    row_counts: dict[str, int] | None = None
    privacy_noise: float = Field(default=0.25, ge=0.0, le=1.0)
    preserve_correlations: bool = True
    seed: int = 42
    column_overrides: dict[str, dict[str, dict[str, str]]] | None = None


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaN/Inf into standard JSON-safe Python types."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj) if not isinstance(obj, (str, bytes, dict, list)) else False:
        return None
    return obj


def _create_session_payload(
    dataset_name: str,
    tables: dict[str, pd.DataFrame],
    foreign_keys: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    detections: dict[str, list[ColumnDetection]] = {}
    profiles: dict[str, dict[str, Any]] = {}

    for tbl_name, df in tables.items():
        dets = detect_table_schema(df, foreign_keys.get(tbl_name, []))
        detections[tbl_name] = dets
        profiles[tbl_name] = profile_table(df, dets)

    SESSIONS[session_id] = {
        "dataset_name": dataset_name,
        "tables": tables,
        "foreign_keys": foreign_keys,
        "detections": detections,
        "profiles": profiles,
        "synth_tables": None,
        "evaluation": None,
    }

    table_summaries: dict[str, Any] = {}
    for tbl_name, df in tables.items():
        dets = detections[tbl_name]
        high_pii = sum(1 for d in dets if d.pii_risk == "HIGH")
        med_pii = sum(1 for d in dets if d.pii_risk == "MEDIUM")
        table_summaries[tbl_name] = {
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "high_pii_count": high_pii,
            "medium_pii_count": med_pii,
            "foreign_keys": foreign_keys.get(tbl_name, []),
            "columns": [d.to_dict() for d in dets],
            "conditioning_column": profiles[tbl_name].get("conditioning_column"),
        }

    return _sanitize_json(
        {
            "session_id": session_id,
            "dataset_name": dataset_name,
            "table_names": list(tables.keys()),
            "tables": table_summaries,
        }
    )


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ghostschema", "mode": "local-first"}


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    return {"samples": list_sample_datasets()}


@app.post("/api/load-sample")
def load_sample(req: SampleLoadRequest) -> JSONResponse:
    try:
        tables, fks = build_sample_dataset(req.sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    payload = _create_session_payload(req.sample_id, tables, fks)
    return JSONResponse(content=payload)


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)) -> JSONResponse:
    filename = file.filename or "dataset.csv"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        tables, fks = load_dataset_bytes(content, filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    payload = _create_session_payload(filename, tables, fks)
    return JSONResponse(content=payload)


@app.post("/api/synthesize")
def run_synthesis(req: SynthesizeRequest) -> JSONResponse:
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found. Upload or load a dataset first.")

    synth_tables = synthesize_all_tables(
        tables=sess["tables"],
        detections_by_table=sess["detections"],
        profiles_by_table=sess["profiles"],
        foreign_keys=sess["foreign_keys"],
        row_counts=req.row_counts,
        scale_factor=req.scale_factor,
        privacy_noise=req.privacy_noise,
        preserve_correlations=req.preserve_correlations,
        seed=req.seed,
        column_overrides=req.column_overrides,
    )
    evaluation = evaluate_all_tables(sess["tables"], synth_tables, sess["detections"])

    sess["synth_tables"] = synth_tables
    sess["evaluation"] = evaluation

    return JSONResponse(content=_sanitize_json({"session_id": req.session_id, "evaluation": evaluation}))


@app.get("/api/export/{session_id}/{fmt}")
def export_synthetic(
    session_id: str,
    fmt: str,
    table: str | None = Query(default=None),
) -> Response:
    sess = SESSIONS.get(session_id)
    if not sess or not sess.get("synth_tables"):
        raise HTTPException(status_code=404, detail="No synthesized dataset found for this session.")

    try:
        payload, media_type, ext = export_tables_bytes(
            sess["synth_tables"], fmt=fmt, primary_table=table
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    stem = Path(sess["dataset_name"]).stem
    if table and ext == "csv":
        dl_name = f"{stem}_{table}_synthetic.{ext}"
    else:
        dl_name = f"{stem}_synthetic.{ext}"

    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )


@app.get("/api/report/{session_id}")
def export_report(session_id: str) -> Response:
    sess = SESSIONS.get(session_id)
    if not sess or not sess.get("evaluation"):
        raise HTTPException(status_code=404, detail="No evaluation report found for this session.")

    stem = Path(sess["dataset_name"]).stem
    report_bytes = json.dumps(_sanitize_json(sess["evaluation"]), indent=2).encode("utf-8")
    return Response(
        content=report_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}_privacy_audit.json"'},
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
