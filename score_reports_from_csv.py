#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from esg_industry import normalize_sasb_industry
from datetime import datetime, timezone

try:
    import requests  # type: ignore
except Exception:
    requests = None


DISCLOSURE_TO_COVERAGE = {
    "not_disclosed": 0.0,
    "partially_disclosed": 50.0,
    "disclosed": 75.0,
    "high_quality_disclosed": 100.0,
}

DISCLOSED_SET = {"partially_disclosed", "disclosed", "high_quality_disclosed"}
FRAMEWORK_ORDER = ["AASB S2", "AASB S1", "SASB", "GRI"]

# Config
DEFAULT_INPUT_PATH = Path("outputs/parsed_csv_gt")
DEFAULT_CSV_GLOB_PATTERN = "*.csv"
DEFAULT_OUT_JSON_DIR = Path("outputs/report_scores_json")
DEFAULT_SUMMARY_CSV = Path("outputs/report_scores_summary.csv")
DEFAULT_UNIT_AUDIT_DIR = Path("outputs/unit_llm_audit")

# Unit-equivalence LLM fallback.
ENABLE_LLM_UNIT_REVIEW = True
DEFAULT_LLM_API_KEY_ENV = "OPENAI_API_KEY"


DEFAULT_UNIT_COMPAT_PROMPT = """You are a strict ESG unit-compatibility fallback judge.
Return JSON only with keys: decision, reason.
decision must be one of: "equivalent", "not_equivalent", "uncertain".
Rubric:
1) equivalent if category-to-specific is within same category, e.g. currency↔USD, emissions↔tCO2e.
2) equivalent if same specific unit (including obvious aliases), e.g. tCO2e↔metric tonnes CO2e.
3) equivalent if same specific currency with scale, e.g. USD↔US$ million.
4) not_equivalent for cross-category mismatch.
5) not_equivalent for different specific units even if physically convertible, e.g. kL↔ML, GJ↔MWh.
6) not_equivalent for different currencies without explicit conversion, e.g. USD↔AUD.
If unclear, return uncertain.
Do not assume exchange rates or conversions.
"""


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Load .env without overriding existing variables."""
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and (key not in os.environ):
                os.environ[key] = val
    except Exception:
        return

# Try a few encodings when reading CSV.
def read_csv_robust(path: Path) -> list[dict[str, str]]:
    encodings = ("utf-8-sig", "utf-8", "gb18030", "latin-1")
    last_err: Exception | None = None
    for enc in encodings:
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except Exception as e:
            last_err = e
    if last_err:
        raise last_err
    raise RuntimeError(f"Failed to read CSV: {path}")

# Clean empty values.
def _clean(v: Any) -> str:
    return "" if v is None else str(v).strip()

# Turn 1/true/yes/y into 1.
def _to_int01(v: Any) -> int:
    s = _clean(v).lower()
    if s in {"1", "true", "yes", "y"}:
        return 1
    return 0

# Turn value into float.
def _to_float(v: Any, default: float = 0.0) -> float:
    s = _clean(v)
    if not s:
        return default
    try:
        return float(s)
    except Exception:
        return default

# Check empty-like values.
def _is_null_like(v: Any) -> bool:
    s = _clean(v).lower()
    return s in {"", "null", "none", "n/a", "na"}

# Turn a cell into a list.
def _parse_list_cell(v: Any) -> list[Any]:
    s = _clean(v)
    if not s:
        return []
    try:
        arr = json.loads(s)
        if isinstance(arr, list):
            return arr
    except Exception:
        pass
    return []

# Clean unit text.
def _normalize_unit(u: str) -> str:
    s = _clean(u).lower()
    s = s.replace("co₂", "co2")
    s = s.replace("²", "2").replace("³", "3")
    s = s.replace("\n", " ")
    s = s.replace(" ", "")
    for ch in ("-", "_", "/", ",", ".", "(", ")", "[", "]"):
        s = s.replace(ch, "")
    return s


CATEGORY_TERMS: dict[str, set[str]] = {
    "currency": {"currency", "presentationcurrency"},
    "percentage": {"percentage", "%"},
    "count": {"number", "count"},
    "emissions": {"emissions"},
    "energy": {"energy"},
    "water_volume": {"watervolume"},
}


SPECIFIC_UNIT_TERMS: dict[str, dict[str, set[str]]] = {
    "currency": {
        "USD": {"usd", "us$", "us$million", "usdmillion", "usdmn"},
        "AUD": {"aud", "a$", "a$million", "audmillion", "audmn"},
    },
    "percentage": {
        "%": {"%", "percent", "percentage", "percentage%"},
    },
    "emissions": {
        "tco2e": {
            "tco2e",
            "metrictonnesco2e",
            "metrictonco2e",
            "metrictonsco2e",
            "tonnesco2e",
            "tonneco2e",
            "tonco2e",
            "co2e",
        },
    },
    "energy": {
        "gj": {"gj", "gigajoule", "gigajoules"},
        "mwh": {"mwh", "megawatthour", "megawatthours"},
        "kwh": {"kwh", "kilowatthour", "kilowatthours"},
    },
    "water_volume": {
        "kl": {"kl", "kilolitre", "kilolitres"},
        "ml": {"ml", "megalitre", "megalitres", "millionsoflitres"},
        "m3": {"m3", "cubicmeter", "cubicmeters", "cubicmetre", "cubicmetres"},
    },
    "mass": {
        "kg": {"kg", "kilogram", "kilograms"},
        "t": {"t", "tonne", "tonnes", "metricton", "metrictons", "metrictonne", "metrictonnes"},
    },
}


def _looks_ambiguous_or_mixed_unit(raw: str) -> bool:
    s = _clean(raw).lower()
    if not s:
        return True
    noisy_markers = (
        "as applicable",
        "various",
        "see note",
        "note to ",
    )
    if any(m in s for m in noisy_markers):
        return True
    # Mixed expressions are delegated to LLM fallback.
    if ";" in s or ("," in s and (" as applicable" in s or "number," in s)):
        return True
    return False

def _extract_currency_code(raw: str) -> str:
    s = _clean(raw).upper()
    if not s:
        return ""
    if "USD" in s or "US$" in s:
        return "USD"
    if "AUD" in s or "A$" in s:
        return "AUD"
    return ""


def _unit_category_and_specific(raw: str) -> tuple[str, str]:
    """
    Returns (category, specific).
    category: normalized broad family, e.g. currency/percentage/emissions/energy/water_volume/count
    specific: normalized specific unit token when determinable, else ""
    """
    s_raw = _clean(raw)
    s = _normalize_unit(s_raw)
    if not s:
        return "", ""
    if _looks_ambiguous_or_mixed_unit(s_raw):
        return "", ""

    # Category-only units from standards side.
    if s in CATEGORY_TERMS["currency"] or "presentationcurrency" in s:
        return "currency", ""
    if s in CATEGORY_TERMS["percentage"] or "percentage" in s:
        return "percentage", "%"
    if s in CATEGORY_TERMS["count"] or "count" in s or "number" in s:
        return "count", ""
    if "entityspecificquantitativeunit" in s:
        return "entity_specific", ""
    if "watervolume" in s:
        return "water_volume", ""
    if "energy" == s:
        return "energy", ""
    if "emissions" == s:
        return "emissions", ""

    # Specific units (aliases collapsed).
    for cat, spec_map in SPECIFIC_UNIT_TERMS.items():
        for spec, aliases in spec_map.items():
            if s in aliases:
                return cat, spec

    ccy = _extract_currency_code(s_raw)
    if ccy:
        return "currency", ccy

    return "", ""


def _unit_equivalent_rule(unit: str, report_unit: str, value: Any) -> bool | None:
    """
    Rule-first unit compatibility.
    Returns:
    - True: equivalent by hard rules
    - False: not equivalent by hard rules
    - None: unknown/ambiguous (eligible for LLM fallback)
    """
    if _is_null_like(value) or _is_null_like(unit) or _is_null_like(report_unit):
        return False

    unit_cat, unit_sp = _unit_category_and_specific(unit)
    rep_cat, rep_sp = _unit_category_and_specific(report_unit)

    # Unparseable/very noisy unit text -> let fallback decide.
    if not unit_cat or not rep_cat:
        return None

    # Cross-category mismatch is hard false.
    if unit_cat != rep_cat:
        return False

    # Category-to-specific within same category is allowed.
    if unit_sp == "" and rep_sp != "":
        return True
    if unit_sp != "" and rep_sp == "":
        return True

    # Both category-only and same family.
    if unit_sp == "" and rep_sp == "":
        return True

    # Both specific: same specific only.
    if unit_cat == "currency":
        # Currency: different currencies are hard false (no FX assumption).
        return unit_sp == rep_sp

    return unit_sp == rep_sp


def _llm_unit_decision(
    unit_raw: str,
    report_unit_raw: str,
    *,
    model: str,
    api_key: str,
    chat_url: str,
    timeout_sec: int = 30,
) -> tuple[str, str]:
    """
    Returns (decision, reason).
    decision in {"equivalent", "not_equivalent", "uncertain"}.
    """
    prompt_base = DEFAULT_UNIT_COMPAT_PROMPT
    prompt = (
        f"{prompt_base}\n\n"
        f"unit_raw: {unit_raw}\n"
        f"report_unit_raw: {report_unit_raw}\n"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 120,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if requests is None:
        return "uncertain", "LLM error: requests is not installed."
    try:
        r = requests.post(chat_url, headers=headers, json=payload, timeout=timeout_sec)
        r.raise_for_status()
        data = r.json()
        txt = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        obj = json.loads(txt)
        decision = _clean(obj.get("decision")).lower()
        reason = _clean(obj.get("reason"))
        if decision not in {"equivalent", "not_equivalent", "uncertain"}:
            return "uncertain", f"Invalid decision from LLM: {decision or 'empty'}"
        return decision, (reason or "No reason provided.")
    except Exception as e:
        return "uncertain", f"LLM error: {e!s}"

# Return 0 if denom is 0.
def _safe_avg(total: float, denom: int) -> float:
    return 0.0 if denom <= 0 else total / denom

# Clean framework name.
def _framework_key(framework: str) -> str:
    f = _clean(framework).upper()
    if f == "AASB S2":
        return "AASB_S2"
    if f == "AASB S1":
        return "AASB_S1"
    if f == "SASB":
        return "SASB"
    if f == "GRI":
        return "GRI"
    return _clean(framework).replace(" ", "_") or "UNKNOWN"

# Score one item.
def _compute_row_scores(row: dict[str, str]) -> dict[str, float | int]:
    expected = _clean(row.get("Expected")).lower() == "expected"
    disclosure = _clean(row.get("Disclosure")).lower()
    disclosed_i = int(expected and disclosure in DISCLOSED_SET)
    expected_i = int(expected)

    # Coverage
    coverage_item = DISCLOSURE_TO_COVERAGE.get(disclosure, 0.0)

    # Depth
    depth_k = (
        _to_int01(row.get("Depth_DefinitionPresent"))
        + _to_int01(row.get("Depth_BoundaryPresent"))
        + _to_int01(row.get("Depth_MethodPresent"))
        + _to_int01(row.get("Depth_DisaggregationPresent"))
    )
    if depth_k <= 0:
        depth_item = 0.0
    elif depth_k == 1:
        depth_item = 50.0
    elif depth_k == 2:
        depth_item = 75.0
    else:
        depth_item = 100.0

    # QT
    category = _clean(row.get("Category"))
    value_present = int(not _is_null_like(row.get("Value")))
    report_unit = _clean(row.get("ReportUnit"))
    unit_present = int(not _is_null_like(report_unit))
    baseline = _to_int01(row.get("Quant_BaselinePresent"))
    target = _to_int01(row.get("Quant_TargetPresent"))
    q_ts = _to_int01(row.get("Quant_TimeSeriesPresent"))
    qt_item = (value_present + unit_present + baseline + target + q_ts) / 5.0 * 100.0
    indicator_applicable = int(
        expected and category == "Quantitative" and disclosure in DISCLOSED_SET
    )

    # VI
    pages = _parse_list_cell(row.get("Page"))
    contexts = _parse_list_cell(row.get("Context"))
    has_page = len(pages) > 0
    has_ctx = len(contexts) > 0
    if has_page and has_ctx:
        vi_base = 50.0
    elif has_page or has_ctx:
        vi_base = 25.0
    else:
        vi_base = 0.0
    ev = _clean(row.get("EvidenceType")).lower()
    vi_adj = 0.0
    if ev in {"table", "mixed"}:
        vi_adj += 15.0
    if _to_int01(row.get("Depth_MethodPresent")) == 1:
        vi_adj += 20.0
    if _to_int01(row.get("Accuracy_ExternalAssurancePresent")) == 1:
        vi_adj += 15.0
    if _to_int01(row.get("Accuracy_InternalConsistencyPresent")) == 0:
        vi_adj -= 20.0
    vi_item = min(100.0, max(0.0, vi_base + vi_adj))
    confidence = _to_float(row.get("Confidence"), 0.0)
    if confidence < 30:
        vi_item = min(vi_item, 50.0)
    elif confidence < 50:
        vi_item = min(vi_item, 75.0)

    # CR
    std_metric = _to_int01(row.get("Comp_StandardizedMetricPresent"))
    c_ts = _to_int01(row.get("Comp_TimeSeriesPresent"))
    if unit_present == 0 and std_metric == 0:
        cr_base = 0.0
    elif unit_present == 1 and std_metric == 1 and c_ts == 1:
        cr_base = 100.0
    elif unit_present == 1 and std_metric == 1:
        cr_base = 75.0
    else:
        cr_base = 50.0
    if _to_int01(row.get("Accuracy_InternalConsistencyPresent")) == 0:
        cr_base = min(cr_base, 50.0)
    unit_rule = _unit_equivalent_rule(_clean(row.get("Unit")), report_unit, row.get("Value"))
    unit_match_bonus = 10.0 if unit_rule is True else 0.0
    cr_item = min(100.0, cr_base + unit_match_bonus)

    return {
        "expected_i": expected_i,
        "disclosed_i": disclosed_i,
        "indicator_applicable": indicator_applicable,
        "coverage_item": coverage_item,
        "depth_item": depth_item,
        "qt_item": qt_item,
        "vi_item": vi_item,
        "cr_item": cr_item,
        "cr_base": cr_base,
        "unit_match_bonus": unit_match_bonus,
        "unit_rule": unit_rule,
    }

# Score one report.
def score_one_report(
    rows: list[dict[str, str]],
    *,
    use_llm_unit: bool,
    llm_model: str,
    llm_api_key: str,
    llm_chat_url: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not rows:
        raise ValueError("No rows found in input CSV.")

    parse_failed_count = sum(
        1
        for r in rows
        if _clean(r.get("evaluation_status")).lower() == "parse_failed"
    )
    if parse_failed_count > 0:
        raise ValueError(
            f"Found {parse_failed_count} rows with evaluation_status=parse_failed. "
            "Please finish groundtruth/cleanup before scoring."
        )

    base = rows[0]
    out: dict[str, Any] = {
        "company_id": _clean(base.get("company_id")),
        "asx_code": _clean(base.get("asx_code")),
        "company_name": _clean(base.get("company_name")),
        "report_year": _clean(base.get("report_year")),
        "report_type": _clean(base.get("report_type")),
        "file_name": _clean(base.get("file_name")),
        "sasb_industry": normalize_sasb_industry(base.get("sasb_industry")),
    }

    framework_rows: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        fw = _clean(r.get("Framework"))
        if fw in FRAMEWORK_ORDER:
            framework_rows.setdefault(fw, []).append(r)

    framework_scores: dict[str, float] = {}
    framework_dimension_scores: dict[str, dict[str, float]] = {}
    unit_audit_rows: list[dict[str, Any]] = []
    for fw in FRAMEWORK_ORDER:
        rs = framework_rows.get(fw, [])
        metrics = {
            "coverage_total": 0.0,
            "coverage_denom": 0,
            "depth_total": 0.0,
            "depth_denom": 0,
            "qt_total": 0.0,
            "qt_denom": 0,
            "vi_total": 0.0,
            "vi_denom": 0,
            "cr_total": 0.0,
            "cr_denom": 0,
        }
        for row in rs:
            if _clean(row.get("evaluation_status")).lower() == "parse_failed":
                continue
            sc = _compute_row_scores(row)
            # Unit LLM fallback: only when rule is unknown and this row participates in CR.
            if (
                use_llm_unit
                and sc["disclosed_i"] == 1
                and sc.get("unit_rule") is None
                and (not _is_null_like(row.get("Unit")))
                and (not _is_null_like(row.get("ReportUnit")))
            ):
                unit_raw = _clean(row.get("Unit"))
                report_unit_raw = _clean(row.get("ReportUnit"))
                score_before = float(sc["cr_item"])
                decision, reason = _llm_unit_decision(
                    unit_raw,
                    report_unit_raw,
                    model=llm_model,
                    api_key=llm_api_key,
                    chat_url=llm_chat_url,
                )
                if decision == "equivalent":
                    sc["cr_item"] = min(100.0, float(sc["cr_base"]) + 10.0)
                else:
                    # not_equivalent / uncertain: no bonus
                    sc["cr_item"] = min(100.0, float(sc["cr_base"]))
                score_after = float(sc["cr_item"])
                unit_audit_rows.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "company_id": out.get("company_id", ""),
                        "file_name": out.get("file_name", ""),
                        "framework": fw,
                        "Code": _clean(row.get("Code")),
                        "unit_raw": unit_raw,
                        "report_unit_raw": report_unit_raw,
                        "rule_match": "unknown",
                        "llm_decision": decision,
                        "score_before": round(score_before, 2),
                        "score_after": round(score_after, 2),
                        "reason": reason,
                        "model": llm_model,
                    }
                )
                print(
                    f"  unit-llm {out.get('file_name','')} {fw} {_clean(row.get('Code'))}: {decision} ({score_before:.1f}->{score_after:.1f})",
                    flush=True,
                )
            metrics["coverage_total"] += sc["coverage_item"] * sc["expected_i"]
            metrics["coverage_denom"] += sc["expected_i"]
            metrics["depth_total"] += sc["depth_item"] * sc["disclosed_i"]
            metrics["depth_denom"] += sc["disclosed_i"]
            metrics["qt_total"] += sc["qt_item"] * sc["indicator_applicable"]
            metrics["qt_denom"] += sc["indicator_applicable"]
            metrics["vi_total"] += sc["vi_item"] * sc["disclosed_i"]
            metrics["vi_denom"] += sc["disclosed_i"]
            metrics["cr_total"] += sc["cr_item"] * sc["disclosed_i"]
            metrics["cr_denom"] += sc["disclosed_i"]

        coverage = _safe_avg(metrics["coverage_total"], metrics["coverage_denom"])
        depth = _safe_avg(metrics["depth_total"], metrics["depth_denom"])
        qt = _safe_avg(metrics["qt_total"], metrics["qt_denom"])
        vi = _safe_avg(metrics["vi_total"], metrics["vi_denom"])
        cr = _safe_avg(metrics["cr_total"], metrics["cr_denom"])
        fw_score = 0.25 * coverage + 0.20 * depth + 0.20 * qt + 0.25 * vi + 0.10 * cr

        key = _framework_key(fw)
        out[key] = {
            "coverage_score": round(coverage, 2),
            "depth_score": round(depth, 2),
            "quantification_targetability_score": round(qt, 2),
            "verifiability_internal_accuracy_score": round(vi, 2),
            "comparability_reporting_consistency_score": round(cr, 2),
            f"{key}_score": round(fw_score, 2),
            "item_count": len(rs),
        }
        framework_scores[fw] = fw_score
        framework_dimension_scores[fw] = {
            "coverage_score": coverage,
            "depth_score": depth,
            "quantification_targetability_score": qt,
            "verifiability_internal_accuracy_score": vi,
            "comparability_reporting_consistency_score": cr,
        }

    has_gri = "GRI" in framework_rows and len(framework_rows.get("GRI", [])) > 0
    s2 = framework_scores.get("AASB S2", 0.0)
    s1 = framework_scores.get("AASB S1", 0.0)
    sasb = framework_scores.get("SASB", 0.0)
    gri = framework_scores.get("GRI", 0.0)
    if has_gri:
        overall = 0.65 * s2 + 0.15 * s1 + 0.10 * sasb + 0.10 * gri
        overall_coverage = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("coverage_score", 0.0)
            + 0.15 * framework_dimension_scores.get("AASB S1", {}).get("coverage_score", 0.0)
            + 0.10 * framework_dimension_scores.get("SASB", {}).get("coverage_score", 0.0)
            + 0.10 * framework_dimension_scores.get("GRI", {}).get("coverage_score", 0.0)
        )
        overall_depth = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("depth_score", 0.0)
            + 0.15 * framework_dimension_scores.get("AASB S1", {}).get("depth_score", 0.0)
            + 0.10 * framework_dimension_scores.get("SASB", {}).get("depth_score", 0.0)
            + 0.10 * framework_dimension_scores.get("GRI", {}).get("depth_score", 0.0)
        )
        overall_qt = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("quantification_targetability_score", 0.0)
            + 0.15 * framework_dimension_scores.get("AASB S1", {}).get("quantification_targetability_score", 0.0)
            + 0.10 * framework_dimension_scores.get("SASB", {}).get("quantification_targetability_score", 0.0)
            + 0.10 * framework_dimension_scores.get("GRI", {}).get("quantification_targetability_score", 0.0)
        )
        overall_vi = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("verifiability_internal_accuracy_score", 0.0)
            + 0.15 * framework_dimension_scores.get("AASB S1", {}).get("verifiability_internal_accuracy_score", 0.0)
            + 0.10 * framework_dimension_scores.get("SASB", {}).get("verifiability_internal_accuracy_score", 0.0)
            + 0.10 * framework_dimension_scores.get("GRI", {}).get("verifiability_internal_accuracy_score", 0.0)
        )
        overall_cr = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("comparability_reporting_consistency_score", 0.0)
            + 0.15 * framework_dimension_scores.get("AASB S1", {}).get("comparability_reporting_consistency_score", 0.0)
            + 0.10 * framework_dimension_scores.get("SASB", {}).get("comparability_reporting_consistency_score", 0.0)
            + 0.10 * framework_dimension_scores.get("GRI", {}).get("comparability_reporting_consistency_score", 0.0)
        )
    else:
        overall = 0.65 * s2 + 0.20 * s1 + 0.15 * sasb
        overall_coverage = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("coverage_score", 0.0)
            + 0.20 * framework_dimension_scores.get("AASB S1", {}).get("coverage_score", 0.0)
            + 0.15 * framework_dimension_scores.get("SASB", {}).get("coverage_score", 0.0)
        )
        overall_depth = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("depth_score", 0.0)
            + 0.20 * framework_dimension_scores.get("AASB S1", {}).get("depth_score", 0.0)
            + 0.15 * framework_dimension_scores.get("SASB", {}).get("depth_score", 0.0)
        )
        overall_qt = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("quantification_targetability_score", 0.0)
            + 0.20 * framework_dimension_scores.get("AASB S1", {}).get("quantification_targetability_score", 0.0)
            + 0.15 * framework_dimension_scores.get("SASB", {}).get("quantification_targetability_score", 0.0)
        )
        overall_vi = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("verifiability_internal_accuracy_score", 0.0)
            + 0.20 * framework_dimension_scores.get("AASB S1", {}).get("verifiability_internal_accuracy_score", 0.0)
            + 0.15 * framework_dimension_scores.get("SASB", {}).get("verifiability_internal_accuracy_score", 0.0)
        )
        overall_cr = (
            0.65 * framework_dimension_scores.get("AASB S2", {}).get("comparability_reporting_consistency_score", 0.0)
            + 0.20 * framework_dimension_scores.get("AASB S1", {}).get("comparability_reporting_consistency_score", 0.0)
            + 0.15 * framework_dimension_scores.get("SASB", {}).get("comparability_reporting_consistency_score", 0.0)
        )

    out["overall_score"] = round(overall, 2)
    out["overall_coverage_score"] = round(overall_coverage, 2)
    out["overall_depth_score"] = round(overall_depth, 2)
    out["overall_quantification_targetability_score"] = round(overall_qt, 2)
    out["overall_verifiability_internal_accuracy_score"] = round(overall_vi, 2)
    out["overall_comparability_reporting_consistency_score"] = round(overall_cr, 2)
    out["has_gri"] = has_gri
    return out, unit_audit_rows

# Get input CSV files.
def iter_input_csvs(input_path: Path, pattern: str) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    return sorted(input_path.glob(pattern))


def main() -> None:
    _load_dotenv(Path(".env"))

    llm_model = os.environ.get("OPENAI_MODEL", "qwen3.5-plus")
    llm_api_key = os.environ.get(DEFAULT_LLM_API_KEY_ENV, "")
    base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    llm_chat_url = f"{base_url}/chat/completions" if base_url else "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

    # Keep CLI simple.
    ap = argparse.ArgumentParser(description="Score report-level JSON from item-level CSV files.")
    ap.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Input CSV file or directory for scoring (default: {DEFAULT_INPUT_PATH}, i.e. parsed_csv_gt).",
    )
    args = ap.parse_args()

    csv_files = iter_input_csvs(args.input, DEFAULT_CSV_GLOB_PATTERN)
    if not csv_files:
        raise RuntimeError("No CSV files found for scoring.")

    out_json_dir = DEFAULT_OUT_JSON_DIR
    summary_csv = DEFAULT_SUMMARY_CSV
    unit_audit_dir = DEFAULT_UNIT_AUDIT_DIR

    out_json_dir.mkdir(parents=True, exist_ok=True)
    unit_audit_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    use_llm_unit = ENABLE_LLM_UNIT_REVIEW
    if use_llm_unit and not llm_api_key:
        raise RuntimeError(
            f"LLM unit fallback enabled but API key env '{DEFAULT_LLM_API_KEY_ENV}' is empty."
        )

    for fp in csv_files:
        rows = read_csv_robust(fp)
        score, unit_audit_rows = score_one_report(
            rows,
            use_llm_unit=use_llm_unit,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            llm_chat_url=llm_chat_url,
        ) 
        stem = Path(score.get("file_name") or fp.stem).stem
        out_json = out_json_dir / f"{stem}.score.json"
        out_json.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
        audit_csv = unit_audit_dir / f"{stem}.csv"
        if unit_audit_rows:
            with audit_csv.open("w", encoding="utf-8-sig", newline="") as af:
                audit_fields = [
                    "timestamp",
                    "company_id",
                    "file_name",
                    "framework",
                    "Code",
                    "unit_raw",
                    "report_unit_raw",
                    "rule_match",
                    "llm_decision",
                    "score_before",
                    "score_after",
                    "reason",
                    "model",
                ]
                aw = csv.DictWriter(af, fieldnames=audit_fields)
                aw.writeheader()
                for ar in unit_audit_rows:
                    aw.writerow({k: ar.get(k, "") for k in audit_fields})
        summary_rows.append(
            {
                "company_id": score.get("company_id", ""),
                "asx_code": score.get("asx_code", ""),
                "sasb_industry": score.get("sasb_industry", ""),
                "report_year": score.get("report_year", ""),
                "report_type": score.get("report_type", ""),
                "file_name": score.get("file_name", ""),
                "AASB_S2_score": (score.get("AASB_S2") or {}).get("AASB_S2_score", 0.0),
                "AASB_S1_score": (score.get("AASB_S1") or {}).get("AASB_S1_score", 0.0),
                "SASB_score": (score.get("SASB") or {}).get("SASB_score", 0.0),
                "GRI_score": (score.get("GRI") or {}).get("GRI_score", 0.0),
                "overall_coverage_score": score.get("overall_coverage_score", 0.0),
                "overall_depth_score": score.get("overall_depth_score", 0.0),
                "overall_quantification_targetability_score": score.get("overall_quantification_targetability_score", 0.0),
                "overall_verifiability_internal_accuracy_score": score.get("overall_verifiability_internal_accuracy_score", 0.0),
                "overall_comparability_reporting_consistency_score": score.get("overall_comparability_reporting_consistency_score", 0.0),
                "overall_score": score.get("overall_score", 0.0),
            }
        )
        if unit_audit_rows:
            print(
                f"scored: {fp.name} -> {out_json}; unit_audit={audit_csv} rows={len(unit_audit_rows)}",
                flush=True,
            )
        else:
            print(f"scored: {fp.name} -> {out_json}; unit_audit=none rows=0", flush=True)

    if summary_csv:
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "company_id",
            "asx_code",
            "sasb_industry",
            "report_year",
            "report_type",
            "file_name",
            "AASB_S2_score",
            "AASB_S1_score",
            "SASB_score",
            "GRI_score",
            "overall_coverage_score",
            "overall_depth_score",
            "overall_quantification_targetability_score",
            "overall_verifiability_internal_accuracy_score",
            "overall_comparability_reporting_consistency_score",
            "overall_score",
        ]
        with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
        print(f"summary: {summary_csv}", flush=True)

    print(f"done. reports_scored={len(summary_rows)}", flush=True)


if __name__ == "__main__":
    main()
