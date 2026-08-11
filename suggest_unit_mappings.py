#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_AUDIT_DIR = Path("outputs/unit_llm_audit")
DEFAULT_OUT_JSON = Path("outputs/unit_mapping_suggestions.json")
DEFAULT_MIN_COUNT = 2


def _clean(v: str) -> str:
    return (v or "").strip()


def _norm(v: str) -> str:
    s = _clean(v).lower()
    s = s.replace("co₂", "co2").replace("²", "2").replace("³", "3")
    s = re.sub(r"\s+", "", s)
    for ch in "-_/,.;:()[]{}":
        s = s.replace(ch, "")
    return s


def _guess_category(unit_raw: str) -> str:
    s = _norm(unit_raw)
    if not s:
        return "unknown"
    if "usd" in s or "aud" in s or "currency" in s or "us$" in unit_raw.lower() or "a$" in unit_raw.lower():
        return "currency"
    if s in {"%", "percent", "percentage"} or "percentage" in s:
        return "percentage"
    if "tco2e" in s or "co2e" in s or "emission" in s:
        return "emissions"
    if "gj" in s or "mwh" in s or "kwh" in s or "energy" in s:
        return "energy"
    if "kl" in s or "ml" in s or "m3" in s or "cubic" in s or "water" in s:
        return "water_volume"
    if "kg" in s or s in {"t", "tonne", "tonnes", "metrictonnes"}:
        return "mass"
    if "count" in s or "number" in s:
        return "count"
    return "unknown"


def _collect_rows(audit_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for fp in sorted(audit_dir.glob("*.csv")):
        try:
            with fp.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    rows.append(r)
        except Exception:
            continue
    return rows


def build_suggestions(rows: list[dict[str, str]], min_count: int) -> dict:
    pair_counter: Counter[tuple[str, str]] = Counter()
    decision_counter: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    sample_reason: dict[tuple[str, str], str] = {}

    for r in rows:
        u = _clean(r.get("unit_raw", ""))
        ru = _clean(r.get("report_unit_raw", ""))
        if not u or not ru:
            continue
        key = (u, ru)
        pair_counter[key] += 1
        d = _clean(r.get("llm_decision", "")).lower() or "unknown"
        decision_counter[key][d] += 1
        if key not in sample_reason:
            sample_reason[key] = _clean(r.get("reason", ""))

    suggestions = []
    for (u, ru), cnt in pair_counter.most_common():
        if cnt < min_count:
            continue
        dc = decision_counter[(u, ru)]
        top_decision, top_count = dc.most_common(1)[0]
        confidence = round(top_count / cnt, 3)
        suggestions.append(
            {
                "unit_raw": u,
                "report_unit_raw": ru,
                "count": cnt,
                "llm_decision_distribution": dict(dc),
                "suggested_action": "add_alias_or_rule" if top_decision == "equivalent" else "keep_unmapped_or_explicit_negative",
                "suggested_category": _guess_category(u),
                "decision_consistency": confidence,
                "sample_reason": sample_reason.get((u, ru), ""),
            }
        )

    return {
        "total_audit_rows": len(rows),
        "total_unique_pairs": len(pair_counter),
        "min_count_threshold": min_count,
        "suggestions": suggestions,
    }


def main() -> None:
    rows = _collect_rows(DEFAULT_AUDIT_DIR)
    result = build_suggestions(rows, DEFAULT_MIN_COUNT)
    DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"audit_rows={result['total_audit_rows']}")
    print(f"unique_pairs={result['total_unique_pairs']}")
    print(f"suggestions={len(result['suggestions'])}")
    print(f"saved={DEFAULT_OUT_JSON}")


if __name__ == "__main__":
    main()

