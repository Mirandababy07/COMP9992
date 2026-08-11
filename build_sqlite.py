#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from esg_industry import normalize_sasb_industry


# ===== configurable paths =====
DB_PATH = Path("outputs/esg.db")
PARSED_CSV_DIR = Path("outputs/parsed_csv_gt")
SCORE_JSON_DIR = Path("outputs/report_scores_json")


def _clean(v: Any) -> str:
    return "" if v is None else str(v).strip()


def _parse_float(v: Any) -> float | None:
    s = _clean(v)
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _parse_int(v: Any) -> int | None:
    s = _clean(v)
    if not s:
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except Exception:
            continue
    raise RuntimeError(f"Unable to read CSV: {path}")


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP INDEX IF EXISTS idx_item_file;
        DROP INDEX IF EXISTS idx_item_code;
        DROP INDEX IF EXISTS idx_report_file;
        DROP TABLE IF EXISTS item_scores;
        DROP TABLE IF EXISTS report_scores;

        CREATE TABLE item_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            company_id TEXT,
            company_name TEXT,
            asx_code TEXT,
            report_year TEXT,
            report_type TEXT,
            framework TEXT,
            code TEXT,
            metric TEXT,
            disclosure TEXT,
            expected TEXT,
            confidence REAL,
            value TEXT,
            report_unit TEXT,
            page TEXT,
            context TEXT,
            depth_definition_present INTEGER,
            depth_boundary_present INTEGER,
            depth_method_present INTEGER,
            depth_disaggregation_present INTEGER,
            quant_baseline_present INTEGER,
            quant_target_present INTEGER,
            quant_time_series_present INTEGER,
            accuracy_internal_consistency_present INTEGER,
            accuracy_external_assurance_present INTEGER,
            comp_standardized_metric_present INTEGER,
            comp_time_series_present INTEGER,
            quantitative_item_present INTEGER,
            source_csv TEXT NOT NULL
        );

        CREATE TABLE report_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT,
            company_name TEXT,
            asx_code TEXT,
            sasb_industry TEXT,
            report_year TEXT,
            report_type TEXT,
            file_name TEXT NOT NULL,
            aasb_s2_score REAL,
            aasb_s1_score REAL,
            sasb_score REAL,
            gri_score REAL,
            overall_coverage_score REAL,
            overall_depth_score REAL,
            overall_quantification_targetability_score REAL,
            overall_verifiability_internal_accuracy_score REAL,
            overall_comparability_reporting_consistency_score REAL,
            overall_score REAL,
            has_gri INTEGER,
            source_json TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_item_file ON item_scores(file_name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_item_code ON item_scores(code)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_report_file ON report_scores(file_name)")
    conn.commit()


def reload_item_scores(conn: sqlite3.Connection, csv_dir: Path) -> int:
    inserted = 0
    for fp in sorted(csv_dir.glob("*.csv")):
        rows = _read_csv_rows(fp)
        for r in rows:
            conn.execute(
                """
                INSERT INTO item_scores (
                    file_name, company_id, company_name, asx_code, report_year, report_type,
                    framework, code, metric, disclosure, expected, confidence,
                    value, report_unit, page, context,
                    depth_definition_present, depth_boundary_present, depth_method_present, depth_disaggregation_present,
                    quant_baseline_present, quant_target_present, quant_time_series_present,
                    accuracy_internal_consistency_present, accuracy_external_assurance_present,
                    comp_standardized_metric_present, comp_time_series_present, quantitative_item_present,
                    source_csv
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _clean(r.get("file_name")),
                    _clean(r.get("company_id")),
                    _clean(r.get("company_name")),
                    _clean(r.get("asx_code")),
                    _clean(r.get("report_year")),
                    _clean(r.get("report_type")),
                    _clean(r.get("Framework")),
                    _clean(r.get("Code")),
                    _clean(r.get("Metric")),
                    _clean(r.get("Disclosure")),
                    _clean(r.get("Expected")),
                    _parse_float(r.get("Confidence")),
                    _clean(r.get("Value")),
                    _clean(r.get("ReportUnit")),
                    _clean(r.get("Page")),
                    _clean(r.get("Context")),
                    _parse_int(r.get("Depth_DefinitionPresent")),
                    _parse_int(r.get("Depth_BoundaryPresent")),
                    _parse_int(r.get("Depth_MethodPresent")),
                    _parse_int(r.get("Depth_DisaggregationPresent")),
                    _parse_int(r.get("Quant_BaselinePresent")),
                    _parse_int(r.get("Quant_TargetPresent")),
                    _parse_int(r.get("Quant_TimeSeriesPresent")),
                    _parse_int(r.get("Accuracy_InternalConsistencyPresent")),
                    _parse_int(r.get("Accuracy_ExternalAssurancePresent")),
                    _parse_int(r.get("Comp_StandardizedMetricPresent")),
                    _parse_int(r.get("Comp_TimeSeriesPresent")),
                    _parse_int(r.get("QuantitativeItemPresent")),
                    str(fp),
                ),
            )
            inserted += 1
    conn.commit()
    return inserted


def reload_report_scores(conn: sqlite3.Connection, json_dir: Path) -> int:
    inserted = 0
    for fp in sorted(json_dir.glob("*.score.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        conn.execute(
            """
            INSERT INTO report_scores (
                company_id, company_name, asx_code, sasb_industry, report_year, report_type, file_name,
                aasb_s2_score, aasb_s1_score, sasb_score, gri_score,
                overall_coverage_score, overall_depth_score, overall_quantification_targetability_score,
                overall_verifiability_internal_accuracy_score, overall_comparability_reporting_consistency_score,
                overall_score, has_gri, source_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _clean(d.get("company_id")),
                _clean(d.get("company_name")),
                _clean(d.get("asx_code")),
                normalize_sasb_industry(d.get("sasb_industry")),
                _clean(d.get("report_year")),
                _clean(d.get("report_type")),
                _clean(d.get("file_name")),
                _parse_float((d.get("AASB_S2") or {}).get("AASB_S2_score")),
                _parse_float((d.get("AASB_S1") or {}).get("AASB_S1_score")),
                _parse_float((d.get("SASB") or {}).get("SASB_score")),
                _parse_float((d.get("GRI") or {}).get("GRI_score")),
                _parse_float(d.get("overall_coverage_score")),
                _parse_float(d.get("overall_depth_score")),
                _parse_float(d.get("overall_quantification_targetability_score")),
                _parse_float(d.get("overall_verifiability_internal_accuracy_score")),
                _parse_float(d.get("overall_comparability_reporting_consistency_score")),
                _parse_float(d.get("overall_score")),
                1 if bool(d.get("has_gri")) else 0,
                str(fp),
            ),
        )
        inserted += 1
    conn.commit()
    return inserted


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        ensure_schema(conn)
        item_n = reload_item_scores(conn, PARSED_CSV_DIR)
        report_n = reload_report_scores(conn, SCORE_JSON_DIR)
        print(f"db={DB_PATH}")
        print(f"item_scores_inserted={item_n}")
        print(f"report_scores_inserted={report_n}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

