#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


DB_PATH = Path("outputs/esg.db")

DEFAULT_QUERY_MODE = "report"
DEFAULT_REPORT_ASX_CODE = "BHP"
DEFAULT_REPORT_YEAR = "2025"
DEFAULT_LOW_ITEMS_FRAMEWORK = "AASB S2"
DEFAULT_LOW_ITEMS_LIMIT = 20

# Same mapping as score_reports_from_csv.DISCLOSURE_TO_COVERAGE
DISCLOSURE_SCORE_MAP = {
    "not_disclosed": 0.0,
    "partially_disclosed": 50.0,
    "disclosed": 75.0,
    "high_quality_disclosed": 100.0,
}
DEFAULT_COMPARE_CODE = "AASBS2-MT-03"
DEFAULT_COMPARE_LIMIT = 100
DEFAULT_ITEM_LIMIT = 10
DEFAULT_AVG_LIMIT = 20
DEFAULT_SCORE_RANKING_LIMIT = 100
DEFAULT_FILTER_YEAR = ""
DEFAULT_FILTER_REPORT_TYPE = ""
DEFAULT_FILTER_SASB_INDUSTRY = ""
DEFAULT_FILTER_ASX_CODE = ""
DEFAULT_SCORE_FIELD = "overall"
DEFAULT_RANK_ORDER = "highest"
DEFAULT_DIMENSION = "coverage"

SCORE_FIELD_COLUMNS = {
    "overall": "overall_score",
    "aasb_s2": "aasb_s2_score",
    "aasb_s1": "aasb_s1_score",
    "sasb": "sasb_score",
    "gri": "gri_score",
    "coverage": "overall_coverage_score",
    "depth": "overall_depth_score",
    "qt": "overall_quantification_targetability_score",
    "vi": "overall_verifiability_internal_accuracy_score",
    "cr": "overall_comparability_reporting_consistency_score",
}

# Backward compatibility for CLI --dimension
DIMENSION_COLUMNS = {k: SCORE_FIELD_COLUMNS[k] for k in ("coverage", "depth", "qt", "vi", "cr")}

YOY_METRICS = [
    "overall_score",
    "aasb_s2_score",
    "aasb_s1_score",
    "sasb_score",
    "gri_score",
    "overall_coverage_score",
    "overall_depth_score",
    "overall_quantification_targetability_score",
    "overall_verifiability_internal_accuracy_score",
    "overall_comparability_reporting_consistency_score",
]

QUERY_MODES = [
    "report",
    "yoy_compare",
    "low_items",
    "code_compare",
    "item_detail",
    "sample_item",
    "avg_scores",
    "score_ranking",
    "dimension_scores",
    "low_score_outliers",
    "industry_scores",
]


def _fetchall_dicts(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    cols = [d[0] for d in cur.description or []]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _fetchone_dict(cur: sqlite3.Cursor) -> dict[str, Any] | None:
    cols = [d[0] for d in cur.description or []]
    row = cur.fetchone()
    if row is None:
        return None
    return dict(zip(cols, row))


def _build_report_filters(
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    filter_asx_code: str = "",
) -> tuple[str, list[str]]:
    clauses = []
    params: list[str] = []
    if filter_year.strip():
        clauses.append("report_year = ?")
        params.append(filter_year.strip())
    if filter_report_type.strip():
        clauses.append("LOWER(report_type) = ?")
        params.append(filter_report_type.strip().lower())
    if filter_sasb_industry.strip():
        industries = _parse_list_param(filter_sasb_industry.replace(",", "|"))
        if len(industries) == 1:
            clauses.append("sasb_industry = ?")
            params.append(industries[0])
        elif len(industries) > 1:
            placeholders = ", ".join("?" * len(industries))
            clauses.append(f"sasb_industry IN ({placeholders})")
            params.extend(industries)
    if filter_asx_code.strip():
        clauses.append("asx_code = ?")
        params.append(filter_asx_code.strip().upper())
    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params


def get_meta(conn: sqlite3.Connection) -> dict[str, Any]:
    years = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT report_year FROM report_scores WHERE report_year IS NOT NULL ORDER BY report_year"
        ).fetchall()
    ]
    report_types = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT report_type FROM report_scores WHERE report_type IS NOT NULL ORDER BY report_type"
        ).fetchall()
    ]
    industries = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT sasb_industry FROM report_scores WHERE sasb_industry IS NOT NULL ORDER BY sasb_industry"
        ).fetchall()
    ]
    companies = _fetchall_dicts(
        conn.execute(
            """
            SELECT DISTINCT asx_code, company_name, company_id
            FROM report_scores
            WHERE asx_code IS NOT NULL
            ORDER BY asx_code
            """
        )
    )
    frameworks = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT framework FROM item_scores WHERE framework IS NOT NULL ORDER BY framework"
        ).fetchall()
    ]
    reports = _fetchall_dicts(
        conn.execute(
            """
            SELECT file_name, asx_code, company_name, report_year, report_type, overall_score
            FROM report_scores
            ORDER BY asx_code ASC, report_year DESC, report_type ASC
            """
        )
    )
    stats = _fetchone_dict(
        conn.execute(
            "SELECT COUNT(*) AS report_count, (SELECT COUNT(*) FROM item_scores) AS item_count FROM report_scores"
        )
    ) or {}
    return {
        "years": years,
        "report_types": report_types,
        "sasb_industries": industries,
        "companies": companies,
        "reports": reports,
        "frameworks": frameworks,
        "dimensions": list(DIMENSION_COLUMNS.keys()),
        "score_fields": list(SCORE_FIELD_COLUMNS.keys()),
        "modes": QUERY_MODES,
        "stats": stats,
    }


def _clean(v: Any) -> str:
    return "" if v is None else str(v).strip()


def _parse_list_param(raw: Any) -> list[str]:
    return [part.strip() for part in _clean(raw).split("|") if part.strip()]


def _parse_report_pairs(raw: Any) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for part in _parse_list_param(raw):
        if ":" not in part:
            continue
        asx, year = part.split(":", 1)
        asx = _clean(asx).upper()
        year = _clean(year)
        if asx and year:
            pairs.append((asx, year))
    return pairs


def get_report_scores(
    conn: sqlite3.Connection,
    asx_codes: list[str] | None = None,
    years: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    if pairs:
        clauses: list[str] = []
        params: list[str] = []
        for asx, year in pairs:
            clauses.append("(asx_code = ? AND report_year = ?)")
            params.extend([asx, year])
        where_sql = f"WHERE {' OR '.join(clauses)}"
    else:
        clauses = []
        params = []
        if years:
            placeholders = ",".join("?" * len(years))
            clauses.append(f"report_year IN ({placeholders})")
            params.extend(years)
        if asx_codes:
            placeholders = ",".join("?" * len(asx_codes))
            clauses.append(f"asx_code IN ({placeholders})")
            params.extend(code.strip().upper() for code in asx_codes)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
    SELECT company_id, company_name, asx_code, report_year, report_type, file_name,
           aasb_s2_score, aasb_s1_score, sasb_score, gri_score, overall_score,
           overall_coverage_score, overall_depth_score,
           overall_quantification_targetability_score,
           overall_verifiability_internal_accuracy_score,
           overall_comparability_reporting_consistency_score,
           sasb_industry
    FROM report_scores
    {where_sql}
    ORDER BY report_year DESC, overall_score DESC, asx_code ASC
    """
    return _fetchall_dicts(conn.execute(sql, params))


def _report_join_filter_clauses(
    prefix: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
) -> tuple[list[str], list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    if filter_year.strip():
        clauses.append(f"{prefix}report_year = ?")
        params.append(filter_year.strip())
    if filter_report_type.strip():
        clauses.append(f"LOWER({prefix}report_type) = ?")
        params.append(filter_report_type.strip().lower())
    if filter_sasb_industry.strip():
        industries = _parse_list_param(filter_sasb_industry.replace(",", "|"))
        if len(industries) == 1:
            clauses.append(f"{prefix}sasb_industry = ?")
            params.append(industries[0])
        elif len(industries) > 1:
            placeholders = ", ".join("?" * len(industries))
            clauses.append(f"{prefix}sasb_industry IN ({placeholders})")
            params.extend(industries)
    return clauses, params


def get_low_items(
    conn: sqlite3.Connection,
    framework: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> list[dict[str, Any]]:
    clauses = ["LOWER(i.expected) = 'expected'"]
    params: list[Any] = []

    if framework.strip():
        clauses.append("i.framework = ?")
        params.append(framework.strip())

    report_clauses, report_params = _report_join_filter_clauses(
        "r.",
        filter_year,
        filter_report_type,
        filter_sasb_industry,
    )
    clauses.extend(report_clauses)
    params.extend(report_params)

    score_case = "\n            ".join(
        f"WHEN '{name}' THEN {score}"
        for name, score in DISCLOSURE_SCORE_MAP.items()
    )
    where_sql = " AND ".join(clauses)
    sql = f"""
    SELECT
        i.framework AS framework,
        i.code AS code,
        i.metric AS metric,
        COUNT(*) AS expected_count,
        SUM(CASE WHEN LOWER(i.disclosure) = 'not_disclosed' THEN 1 ELSE 0 END) AS not_disclosed_count,
        SUM(CASE WHEN LOWER(i.disclosure) = 'partially_disclosed' THEN 1 ELSE 0 END) AS partially_disclosed_count,
        SUM(CASE WHEN LOWER(i.disclosure) = 'disclosed' THEN 1 ELSE 0 END) AS disclosed_count,
        SUM(CASE WHEN LOWER(i.disclosure) = 'high_quality_disclosed' THEN 1 ELSE 0 END) AS high_quality_disclosed_count,
        SUM(CASE LOWER(i.disclosure)
            {score_case}
            ELSE 0.0
        END) * 1.0 / COUNT(*) AS avg_disclosure_score
    FROM item_scores i
    INNER JOIN report_scores r ON i.file_name = r.file_name
    WHERE {where_sql}
    GROUP BY i.framework, i.code, i.metric
    ORDER BY avg_disclosure_score ASC, i.code ASC, i.metric ASC
    LIMIT ?
    """
    rows = _fetchall_dicts(conn.execute(sql, params + [limit]))
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
    return rows


def get_code_compare(conn: sqlite3.Connection, code: str, limit: int) -> list[dict[str, Any]]:
    sql = """
    SELECT company_id, asx_code, report_year, report_type, file_name,
           framework, code, metric, disclosure, confidence, value, report_unit
    FROM item_scores
    WHERE code = ?
    ORDER BY report_year DESC, company_id ASC
    LIMIT ?
    """
    return _fetchall_dicts(conn.execute(sql, (code, limit)))


def get_item_detail(
    conn: sqlite3.Connection,
    asx_code: str,
    year: str,
    code: str,
    limit: int,
    file_name: str = "",
) -> list[dict[str, Any]]:
    sql = """
    SELECT file_name, company_id, company_name, asx_code, report_year, report_type,
           framework, code, metric, disclosure, expected, confidence,
           value, report_unit, page, context,
           depth_definition_present, depth_boundary_present, depth_method_present, depth_disaggregation_present,
           quant_baseline_present, quant_target_present, quant_time_series_present,
           accuracy_internal_consistency_present, accuracy_external_assurance_present,
           comp_standardized_metric_present, comp_time_series_present, quantitative_item_present
    FROM item_scores
    WHERE LOWER(expected) = 'expected'
    """
    params: list[str | int] = []
    if file_name.strip():
        sql += " AND file_name = ?"
        params.append(file_name.strip())
    else:
        if asx_code.strip():
            sql += " AND asx_code = ?"
            params.append(asx_code.strip().upper())
        if year.strip():
            sql += " AND report_year = ?"
            params.append(year.strip())
    if code.strip():
        sql += " AND code = ?"
        params.append(code.strip())
    sql += " ORDER BY asx_code ASC, report_year DESC, framework ASC, code ASC LIMIT ?"
    params.append(limit)
    return _fetchall_dicts(conn.execute(sql, params))


def get_sample_item(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    sql = """
    SELECT file_name, company_id, company_name, asx_code, report_year, report_type,
           framework, code, metric, disclosure, expected, confidence,
           value, report_unit, page, context,
           depth_definition_present, depth_boundary_present, depth_method_present, depth_disaggregation_present,
           quant_baseline_present, quant_target_present, quant_time_series_present,
           accuracy_internal_consistency_present, accuracy_external_assurance_present,
           comp_standardized_metric_present, comp_time_series_present, quantitative_item_present
    FROM item_scores
    LIMIT 1
    """
    return _fetchall_dicts(conn.execute(sql))


def get_avg_scores(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
) -> dict[str, Any]:
    where_sql, params = _build_report_filters(filter_year, filter_report_type, filter_sasb_industry)
    sql = f"""
    SELECT
        COUNT(*) AS report_count,
        AVG(aasb_s2_score) AS avg_aasb_s2_score,
        AVG(aasb_s1_score) AS avg_aasb_s1_score,
        AVG(sasb_score) AS avg_sasb_score,
        AVG(gri_score) AS avg_gri_score,
        AVG(overall_score) AS avg_overall_score,
        AVG(overall_coverage_score) AS avg_overall_coverage_score,
        AVG(overall_depth_score) AS avg_overall_depth_score,
        AVG(overall_quantification_targetability_score) AS avg_overall_quantification_targetability_score,
        AVG(overall_verifiability_internal_accuracy_score) AS avg_overall_verifiability_internal_accuracy_score,
        AVG(overall_comparability_reporting_consistency_score) AS avg_overall_comparability_reporting_consistency_score
    FROM report_scores
    {where_sql}
    """
    return _fetchone_dict(conn.execute(sql, params)) or {}


def _resolve_score_field(score_field: str) -> str:
    key = _clean(score_field).lower()
    if key in SCORE_FIELD_COLUMNS:
        return key
    if key in DIMENSION_COLUMNS:
        return key
    return DEFAULT_SCORE_FIELD


def get_score_ranking(
    conn: sqlite3.Connection,
    score_field: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    rank_order: str,
    limit: int,
) -> list[dict[str, Any]]:
    field_key = _resolve_score_field(score_field)
    col = SCORE_FIELD_COLUMNS[field_key]
    where_sql, params = _build_report_filters(filter_year, filter_report_type, filter_sasb_industry)
    direction = "ASC" if _clean(rank_order).lower() == "lowest" else "DESC"
    sql = f"""
    SELECT company_id, company_name, asx_code, sasb_industry, report_year, report_type, file_name, {col} AS score_value
    FROM report_scores
    {where_sql}
    ORDER BY {col} {direction}, asx_code ASC
    LIMIT ?
    """
    return _fetchall_dicts(conn.execute(sql, params + [limit]))


def get_dimension_scores(
    conn: sqlite3.Connection,
    dimension: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    filter_asx_code: str,
    limit: int,
) -> list[dict[str, Any]]:
    rows = get_score_ranking(
        conn,
        dimension,
        filter_year,
        filter_report_type,
        filter_sasb_industry,
        "highest",
        limit,
    )
    if filter_asx_code.strip():
        code = filter_asx_code.strip().upper()
        rows = [r for r in rows if _clean(r.get("asx_code")).upper() == code]
    for r in rows:
        if "score_value" in r:
            r["dimension_score"] = r["score_value"]
    return rows


def get_low_score_outliers(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> list[dict[str, Any]]:
    rows = get_score_ranking(
        conn,
        "overall",
        filter_year,
        filter_report_type,
        filter_sasb_industry,
        "lowest",
        limit,
    )
    for r in rows:
        if "score_value" in r:
            r["overall_score"] = r["score_value"]
    return rows


def get_filtered_report_scores(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
) -> list[dict[str, Any]]:
    where_sql, params = _build_report_filters(filter_year, filter_report_type, filter_sasb_industry)
    sql = f"""
    SELECT company_id, company_name, asx_code, sasb_industry, report_year, report_type, file_name,
           aasb_s2_score, aasb_s1_score, sasb_score, gri_score, overall_score,
           overall_coverage_score, overall_depth_score,
           overall_quantification_targetability_score,
           overall_verifiability_internal_accuracy_score,
           overall_comparability_reporting_consistency_score
    FROM report_scores
    {where_sql}
    ORDER BY overall_score DESC, asx_code ASC
    """
    return _fetchall_dicts(conn.execute(sql, params))


def get_yoy_compare(
    conn: sqlite3.Connection,
    year_from: str,
    year_to: str,
    filter_report_type: str,
    filter_sasb_industry: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y1 = year_from.strip() or "2024"
    y2 = year_to.strip() or "2025"
    metric_sql = []
    for name in YOY_METRICS:
        metric_sql.append(f"y1.{name} AS {name}_from")
        metric_sql.append(f"y2.{name} AS {name}_to")
        metric_sql.append(f"(y2.{name} - y1.{name}) AS {name}_delta")
    clauses = ["y1.report_year = ?", "y2.report_year = ?"]
    params: list[str] = [y1, y2]

    report_type_filter = filter_report_type.strip().lower()
    if report_type_filter:
        join_type = " AND y1.report_type = y2.report_type"
        clauses.append("LOWER(y1.report_type) = ?")
        clauses.append("LOWER(y2.report_type) = ?")
        params.extend([report_type_filter, report_type_filter])
    else:
        join_type = ""

    if filter_sasb_industry.strip():
        clauses.append("y1.sasb_industry = ?")
        params.append(filter_sasb_industry.strip())
    sql = f"""
    SELECT y1.asx_code, y1.company_name,
           y1.report_type AS report_type_from, y2.report_type AS report_type_to,
           y1.sasb_industry,
           {", ".join(metric_sql)}
    FROM report_scores y1
    JOIN report_scores y2
      ON y1.asx_code = y2.asx_code{join_type}
    WHERE {" AND ".join(clauses)}
    ORDER BY (y2.overall_score - y1.overall_score) DESC, y1.asx_code ASC
    """
    rows = _fetchall_dicts(conn.execute(sql, params))
    deltas = [r["overall_score_delta"] for r in rows if r.get("overall_score_delta") is not None]
    summary = {
        "pair_count": len(rows),
        "year_from": y1,
        "year_to": y2,
        "up_count": sum(1 for d in deltas if d > 0.005),
        "down_count": sum(1 for d in deltas if d < -0.005),
        "flat_count": sum(1 for d in deltas if -0.005 <= d <= 0.005),
        "avg_overall_delta": (sum(deltas) / len(deltas)) if deltas else None,
    }
    return rows, summary


def get_industry_scores(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> list[dict[str, Any]]:
    where_sql, params = _build_report_filters(filter_year, filter_report_type, filter_sasb_industry)
    sql = f"""
    SELECT company_id, company_name, asx_code, sasb_industry, report_year, report_type, file_name,
           aasb_s2_score, aasb_s1_score, sasb_score, gri_score, overall_score
    FROM report_scores
    {where_sql}
    ORDER BY sasb_industry ASC, overall_score DESC, asx_code ASC
    LIMIT ?
    """
    return _fetchall_dicts(conn.execute(sql, params + [limit]))


def run_query(conn: sqlite3.Connection, mode: str, params: dict[str, Any]) -> dict[str, Any]:
    if mode == "report":
        pairs = _parse_report_pairs(params.get("report_pairs", ""))
        if pairs:
            rows = get_report_scores(conn, pairs=pairs)
            filtered = True
        else:
            asx_codes = _parse_list_param(params.get("asx_codes", ""))
            years = _parse_list_param(params.get("years", ""))
            if not asx_codes and params.get("asx_code"):
                asx_codes = [_clean(params["asx_code"])]
            if not years and params.get("year"):
                years = [_clean(params["year"])]
            rows = get_report_scores(conn, asx_codes, years)
            filtered = bool(asx_codes or years)
        return {
            "mode": mode,
            "rows": rows,
            "count": len(rows),
            "filtered": filtered,
        }
    if mode == "yoy_compare":
        rows, summary = get_yoy_compare(
            conn,
            params.get("year_from", "2024"),
            params.get("year_to", "2025"),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
        )
        return {"mode": mode, "rows": rows, "count": len(rows), "summary": summary}
    if mode == "low_items":
        rows = get_low_items(
            conn,
            params.get("framework", DEFAULT_LOW_ITEMS_FRAMEWORK),
            params.get("filter_year", ""),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
            int(params.get("low_items_limit", DEFAULT_LOW_ITEMS_LIMIT)),
        )
        return {"mode": mode, "rows": rows, "count": len(rows)}
    if mode == "code_compare":
        rows = get_code_compare(
            conn,
            params.get("code", DEFAULT_COMPARE_CODE),
            int(params.get("compare_limit", DEFAULT_COMPARE_LIMIT)),
        )
        return {"mode": mode, "rows": rows, "count": len(rows)}
    if mode == "item_detail":
        rows = get_item_detail(
            conn,
            params.get("asx_code", ""),
            params.get("year", ""),
            params.get("code", ""),
            int(params.get("item_limit", DEFAULT_ITEM_LIMIT)),
            params.get("file_name", ""),
        )
        return {"mode": mode, "rows": rows, "count": len(rows)}
    if mode == "sample_item":
        rows = get_sample_item(conn)
        return {"mode": mode, "rows": rows, "count": len(rows)}
    if mode == "avg_scores":
        filter_year = params.get("filter_year", "")
        filter_report_type = params.get("filter_report_type", "")
        filter_sasb_industry = params.get("filter_sasb_industry", "")
        summary = get_avg_scores(conn, filter_year, filter_report_type, filter_sasb_industry)
        rows = get_filtered_report_scores(conn, filter_year, filter_report_type, filter_sasb_industry)
        return {"mode": mode, "summary": summary, "rows": rows, "count": len(rows)}
    if mode == "score_ranking":
        score_field = _resolve_score_field(params.get("score_field", DEFAULT_SCORE_FIELD))
        rank_order = params.get("rank_order", DEFAULT_RANK_ORDER) or DEFAULT_RANK_ORDER
        limit = int(params.get("avg_limit", DEFAULT_SCORE_RANKING_LIMIT))
        rows = get_score_ranking(
            conn,
            score_field,
            params.get("filter_year", ""),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
            rank_order,
            limit,
        )
        return {
            "mode": mode,
            "rows": rows,
            "count": len(rows),
            "score_field": score_field,
            "rank_order": rank_order,
        }
    if mode == "dimension_scores":
        rows = get_dimension_scores(
            conn,
            params.get("dimension", DEFAULT_DIMENSION),
            params.get("filter_year", ""),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
            params.get("filter_asx_code", ""),
            int(params.get("avg_limit", DEFAULT_AVG_LIMIT)),
        )
        return {"mode": mode, "rows": rows, "count": len(rows), "dimension": params.get("dimension", DEFAULT_DIMENSION)}
    if mode == "low_score_outliers":
        rows = get_low_score_outliers(
            conn,
            params.get("filter_year", ""),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
            int(params.get("avg_limit", DEFAULT_AVG_LIMIT)),
        )
        return {"mode": mode, "rows": rows, "count": len(rows)}
    if mode == "industry_scores":
        rows = get_industry_scores(
            conn,
            params.get("filter_year", ""),
            params.get("filter_report_type", ""),
            params.get("filter_sasb_industry", ""),
            int(params.get("avg_limit", DEFAULT_AVG_LIMIT)),
        )
        return {"mode": mode, "rows": rows, "count": len(rows)}
    raise ValueError(f"Unknown mode: {mode}")


def query_report_scores(conn: sqlite3.Connection, asx_code: str, year: str) -> None:
    asx_codes = [asx_code.strip().upper()] if asx_code.strip() else []
    years = [year.strip()] if year.strip() else []
    rows = get_report_scores(conn, asx_codes, years)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_low_items(
    conn: sqlite3.Connection,
    framework: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> None:
    rows = get_low_items(conn, framework, filter_year, filter_report_type, filter_sasb_industry, limit)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_code_compare(conn: sqlite3.Connection, code: str, limit: int) -> None:
    rows = get_code_compare(conn, code, limit)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_item_detail(
    conn: sqlite3.Connection,
    asx_code: str,
    year: str,
    code: str,
    limit: int,
) -> None:
    rows = get_item_detail(conn, asx_code, year, code, limit)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_sample_item(conn: sqlite3.Connection) -> None:
    rows = get_sample_item(conn)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_avg_scores(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
) -> None:
    print(get_avg_scores(conn, filter_year, filter_report_type, filter_sasb_industry))


def query_score_ranking(
    conn: sqlite3.Connection,
    score_field: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    rank_order: str,
    limit: int,
) -> None:
    rows = get_score_ranking(
        conn, score_field, filter_year, filter_report_type, filter_sasb_industry, rank_order, limit
    )
    print(f"rows={len(rows)} score_field={_resolve_score_field(score_field)} order={rank_order}")
    for r in rows:
        print(tuple(r.values()))


def query_dimension_scores(
    conn: sqlite3.Connection,
    dimension: str,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    filter_asx_code: str,
    limit: int,
) -> None:
    rows = get_dimension_scores(
        conn, dimension, filter_year, filter_report_type, filter_sasb_industry, filter_asx_code, limit
    )
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_low_score_outliers(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> None:
    rows = get_low_score_outliers(conn, filter_year, filter_report_type, filter_sasb_industry, limit)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def query_industry_scores(
    conn: sqlite3.Connection,
    filter_year: str,
    filter_report_type: str,
    filter_sasb_industry: str,
    limit: int,
) -> None:
    rows = get_industry_scores(conn, filter_year, filter_report_type, filter_sasb_industry, limit)
    print(f"rows={len(rows)}")
    for r in rows:
        print(tuple(r.values()))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Query the ESG SQLite database.")
    ap.add_argument(
        "--mode",
        choices=QUERY_MODES,
        default=DEFAULT_QUERY_MODE,
        help=f"Query mode (default: {DEFAULT_QUERY_MODE})",
    )
    ap.add_argument(
        "--asx-code",
        default=DEFAULT_REPORT_ASX_CODE,
        help=f"ASX code for report mode (default: {DEFAULT_REPORT_ASX_CODE})",
    )
    ap.add_argument(
        "--year",
        default=DEFAULT_REPORT_YEAR,
        help=f"Report year for report mode (default: {DEFAULT_REPORT_YEAR})",
    )
    ap.add_argument(
        "--framework",
        default=DEFAULT_LOW_ITEMS_FRAMEWORK,
        help=f"Framework for low_items mode (default: {DEFAULT_LOW_ITEMS_FRAMEWORK})",
    )
    ap.add_argument(
        "--low-items-limit",
        type=int,
        default=DEFAULT_LOW_ITEMS_LIMIT,
        help=f"Result limit for low_items mode (default: {DEFAULT_LOW_ITEMS_LIMIT})",
    )
    ap.add_argument(
        "--compare-limit",
        type=int,
        default=DEFAULT_COMPARE_LIMIT,
        help=f"Result limit for code_compare mode (default: {DEFAULT_COMPARE_LIMIT})",
    )
    ap.add_argument(
        "--code",
        default=DEFAULT_COMPARE_CODE,
        help=f"Metric code for code_compare/item_detail modes (default: {DEFAULT_COMPARE_CODE})",
    )
    ap.add_argument(
        "--item-limit",
        type=int,
        default=DEFAULT_ITEM_LIMIT,
        help=f"Result limit for item_detail mode (default: {DEFAULT_ITEM_LIMIT})",
    )
    ap.add_argument(
        "--avg-limit",
        type=int,
        default=DEFAULT_AVG_LIMIT,
        help=f"Result limit for score_ranking (default: {DEFAULT_SCORE_RANKING_LIMIT}) and other filtered modes",
    )
    ap.add_argument(
        "--filter-year",
        default=DEFAULT_FILTER_YEAR,
        help="Optional year filter for avg_scores/score_ranking and related modes",
    )
    ap.add_argument(
        "--filter-report-type",
        default=DEFAULT_FILTER_REPORT_TYPE,
        help="Optional report_type filter for avg_scores/score_ranking and related modes",
    )
    ap.add_argument(
        "--filter-sasb-industry",
        default=DEFAULT_FILTER_SASB_INDUSTRY,
        help="Optional sasb_industry filter for avg_scores/score_ranking and related modes",
    )
    ap.add_argument(
        "--filter-asx-code",
        default=DEFAULT_FILTER_ASX_CODE,
        help="Optional asx_code filter for dimension_scores (legacy)",
    )
    ap.add_argument(
        "--score-field",
        choices=list(SCORE_FIELD_COLUMNS.keys()),
        default=DEFAULT_SCORE_FIELD,
        help=f"Score column for score_ranking mode (default: {DEFAULT_SCORE_FIELD})",
    )
    ap.add_argument(
        "--rank-order",
        choices=("highest", "lowest"),
        default=DEFAULT_RANK_ORDER,
        help=f"Sort order for score_ranking mode (default: {DEFAULT_RANK_ORDER})",
    )
    ap.add_argument(
        "--dimension",
        choices=list(DIMENSION_COLUMNS.keys()),
        default=DEFAULT_DIMENSION,
        help=f"Legacy dimension key for dimension_scores mode (default: {DEFAULT_DIMENSION})",
    )
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DB not found: {DB_PATH}. Run build_sqlite.py first.")
    conn = sqlite3.connect(DB_PATH)
    try:
        if args.mode == "report":
            query_report_scores(conn, args.asx_code, args.year)
        elif args.mode == "low_items":
            query_low_items(
                conn,
                args.framework,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
                args.low_items_limit,
            )
        elif args.mode == "code_compare":
            query_code_compare(conn, args.code, args.compare_limit)
        elif args.mode == "item_detail":
            query_item_detail(conn, args.asx_code, args.year, args.code, args.item_limit)
        elif args.mode == "sample_item":
            query_sample_item(conn)
        elif args.mode == "avg_scores":
            query_avg_scores(
                conn,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
            )
        elif args.mode == "score_ranking":
            query_score_ranking(
                conn,
                args.score_field,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
                args.rank_order,
                args.avg_limit,
            )
        elif args.mode == "dimension_scores":
            query_dimension_scores(
                conn,
                args.dimension,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
                args.filter_asx_code,
                args.avg_limit,
            )
        elif args.mode == "low_score_outliers":
            query_low_score_outliers(
                conn,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
                args.avg_limit,
            )
        elif args.mode == "industry_scores":
            query_industry_scores(
                conn,
                args.filter_year,
                args.filter_report_type,
                args.filter_sasb_industry,
                args.avg_limit,
            )
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
