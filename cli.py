"""Command-line interface for GhostSchema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluator import evaluate_all_tables
from .io_loader import export_tables_bytes, load_dataset_bytes
from .pii_detector import detect_table_schema
from .profiler import profile_table
from .synthesizer import synthesize_all_tables


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghostschema",
        description="Local-First Privacy Vault & Synthetic Data Twin Generator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan a CSV, JSON, or SQLite file for PII & schema")
    scan_p.add_argument("input", type=Path, help="Path to input CSV, JSON, or SQLite file")

    gen_p = sub.add_parser("synthesize", help="Generate a synthetic twin dataset and audit report")
    gen_p.add_argument("input", type=Path, help="Path to input CSV, JSON, or SQLite file")
    gen_p.add_argument("-o", "--output", type=Path, required=True, help="Output file path (.csv, .json, or .sqlite)")
    gen_p.add_argument("--scale", type=float, default=1.0, help="Row scale factor (default: 1.0)")
    gen_p.add_argument("--noise", type=float, default=0.25, help="Privacy noise 0.0-1.0 (default: 0.25)")
    gen_p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    gen_p.add_argument("--report", type=Path, default=None, help="Optional JSON path to save fidelity & privacy audit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 1

    tables, fks = load_dataset_bytes(args.input.read_bytes(), args.input.name)
    detections = {name: detect_table_schema(df, fks.get(name, [])) for name, df in tables.items()}

    if args.command == "scan":
        summary = {
            name: [d.to_dict() for d in dets]
            for name, dets in detections.items()
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "synthesize":
        profiles = {name: profile_table(df, detections[name]) for name, df in tables.items()}
        synth = synthesize_all_tables(
            tables=tables,
            detections_by_table=detections,
            profiles_by_table=profiles,
            foreign_keys=fks,
            scale_factor=args.scale,
            privacy_noise=args.noise,
            seed=args.seed,
        )
        evaluation = evaluate_all_tables(tables, synth, detections)

        out_ext = args.output.suffix.lstrip(".").lower() or "csv"
        if out_ext == "db":
            out_ext = "sqlite"
        payload, _, _ = export_tables_bytes(synth, out_ext)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)

        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

        print(
            f"Generated synthetic twin -> {args.output} | "
            f"Privacy Score: {evaluation['overall_privacy_score']}% | "
            f"Fidelity Score: {evaluation['overall_fidelity_score']}%"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
