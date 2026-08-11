#!/usr/bin/env python3
"""
Per-report item template CSV (no LLM).

For each manifest row, builds the same Final Item Set as batch_parse_manifest_p1.py
and writes:  <pdf_stem>.csv  (same basename as the PDF, under --out-dir)

Use case: open PDF + CSV in ChatGPT / manual workflow without API file-parse tokens;
or annotate Expected / Disclosure offline then merge later.

Always sets Expected=expected when ApplicabilityType is mandatory (matches Rubric;
in your library this is effectively AASB S2 mandatory rows).

Also writes a one-row-per-report pool summary CSV (company_id, file_name, counts).
Default path: this repo’s data/part1/item_pool_summary.csv (not tied to --out-dir).

Existing per-report CSVs are always overwritten on each run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
STANDARDS_DIR = ROOT / "standards"
AASB_S2_ALL = STANDARDS_DIR / "AASB_metrics" / "AASBS2_all.json"
AASB_S1_ALL = STANDARDS_DIR / "AASB_metrics" / "AASBS1_all.json"
SASB_MANIFEST = STANDARDS_DIR / "SASB_metrics" / "manifest.json"

# Config
DEFAULT_INPUT_MANIFEST = Path("manifest_p1_classified_v1.csv")
DEFAULT_OUT_DIR = Path("data/part1")
DEFAULT_WRITE_SUMMARY = True
DEFAULT_SUMMARY_CSV = Path("data/part1/item_pool_summary.csv")

GRI_SECTOR_TO_ALL_FILE = {
    "GRI_11": "oil_and_gas_sector_all.json",
    "GRI_12": "coal_sector_all.json",
    "GRI_13": "agriculture_aquaculture_and_fishing_sectors_all.json",
    "GRI_14": "mining_sector_all.json",
}


def _clean(v) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _load_json_array(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def read_csv_robust(path: Path) -> pd.DataFrame:
    encodings = ("utf-8-sig", "utf-8", "gb18030", "latin-1")
    last_err: Exception | None = None
    for enc in encodings:
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
        except Exception as e:  # pragma: no cover
            last_err = e
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Failed to read CSV: {path}")


def _sasb_file_for_industry(sasb_industry: str) -> str:
    if not SASB_MANIFEST.exists():
        return ""
    try:
        manifest = json.loads(SASB_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return ""
    mapping = manifest.get("semi_industry_to_file") if isinstance(manifest, dict) else {}
    if not isinstance(mapping, dict):
        return ""

    # First try exact key.
    exact = str(mapping.get(sasb_industry, "") or "")
    if exact:
        return exact

    # Then normalize common delimiter variants (e.g., "_", "-", "–").
    normalized = " ".join(
        sasb_industry.replace("_", " – ").replace(" - ", " – ").replace("—", "–").split()
    ).strip()
    if normalized != sasb_industry:
        hit = str(mapping.get(normalized, "") or "")
        if hit:
            return hit

    # Last resort: compare by a normalized signature.
    def _sig(s: str) -> str:
        return " ".join(
            s.replace("_", " ")
            .replace("-", " ")
            .replace("–", " ")
            .replace("&", " and ")
            .lower()
            .split()
        )

    target = _sig(sasb_industry)
    for k, v in mapping.items():
        if isinstance(k, str) and _sig(k) == target:
            return str(v or "")

    return ""


def build_final_items(sasb_industry: str, gri_sector: str) -> tuple[list[dict], dict]:
    aasb_s2_items = _load_json_array(AASB_S2_ALL)
    aasb_s1_items = _load_json_array(AASB_S1_ALL)

    sasb_file = _sasb_file_for_industry(_clean(sasb_industry))
    sasb_items = _load_json_array(STANDARDS_DIR / "SASB_metrics" / sasb_file) if sasb_file else []

    gkey = _clean(gri_sector).upper()
    gri_file = GRI_SECTOR_TO_ALL_FILE.get(gkey, "")
    gri_items = _load_json_array(STANDARDS_DIR / "GRI_metrics" / gri_file) if gri_file else []

    all_items = [*aasb_s2_items, *aasb_s1_items, *sasb_items, *gri_items]
    pool_meta = {
        "aasb_s2_count": len(aasb_s2_items),
        "aasb_s1_count": len(aasb_s1_items),
        "sasb_count": len(sasb_items),
        "sasb_file": sasb_file,
        "gri_count": len(gri_items),
        "gri_file": gri_file,
        "total_items": len(all_items),
    }
    return all_items, pool_meta


def _stem(file_name: str) -> str:
    return Path(file_name).stem


def _csv_path_for_pdf(out_dir: Path, file_name: str) -> Path:
    """Same basename as PDF: foo.pdf -> foo.csv"""
    return out_dir / f"{_stem(file_name)}.csv"


def _pool_line(pool_meta: dict) -> str:
    sf = pool_meta.get("sasb_file") or "-"
    gf = pool_meta.get("gri_file") or "-"
    return (
        f"item pool: AASBS2={pool_meta['aasb_s2_count']}"
        f" + AASBS1={pool_meta['aasb_s1_count']}"
        f" + SASB={pool_meta['sasb_count']}({sf})"
        f" + GRI={pool_meta['gri_count']}({gf})"
        f" => total={pool_meta['total_items']}"
    )


def row_for_item(meta: dict, item: dict) -> dict[str, str]:
    ap = (item.get("ApplicabilityType") or "").strip().lower()
    exp = ""
    exp_r = ""
    if ap == "mandatory":
        exp = "expected"
        exp_r = ""

    base = {
        "company_id": meta["company_id"],
        "company_name": meta["company_name"],
        "asx_code": meta["asx_code"],
        "report_year": meta["report_year"],
        "report_type": meta["report_type"],
        "file_name": meta["file_name"],
        "sasb_industry": meta["sasb_industry"],
        "gri_sector": meta["gri_sector"],

        "Metric": item.get("Metric") or "",
        "Framework": item.get("Framework") or "",
        "Category": item.get("Category") or "",
        "Unit": item.get("Unit") or "",
        "Code": item.get("Code") or "",
        "Topic": item.get("Topic") or "",
        "Type": item.get("Type") or "",
        "ApplicabilityType": item.get("ApplicabilityType") or "",

        "Value": "null",
        "ReportUnit": "null",
        "Page": "[]",
        "Context": "[]",
        "EvidenceType": "",
        "Expected": exp,
        "ExpectedRationale": exp_r,
        "Disclosure": "",
        "Confidence": "",

        "Depth_DefinitionPresent": "",
        "Depth_BoundaryPresent": "",
        "Depth_MethodPresent": "",
        "Depth_DisaggregationPresent": "",
        "Quant_BaselinePresent": "",
        "Quant_TargetPresent": "",
        "Quant_TimeSeriesPresent": "",
        "Accuracy_InternalConsistencyPresent": "",
        "Accuracy_ExternalAssurancePresent": "",
        "Comp_StandardizedMetricPresent": "",
        "Comp_TimeSeriesPresent": "",

        "DisclosureRationale": "",
        "CoverageNote": "",
        "DepthNote": "",
        "QuantNote": "",
        "AccuracyNote": "",
        "ComparabilityNote": "",
    }
    return {k: str(v) if v is not None else "" for k, v in base.items()}


SUMMARY_FIELDNAMES = (
    "company_id",
    "file_name",
    "AASBS2",
    "AASBS1",
    "SASB",
    "GRI",
    "total",
)


def _summary_row(company_id: str, file_name: str, pool_meta: dict) -> dict[str, str | int]:
    return {
        "company_id": company_id,
        "file_name": file_name,
        "AASBS2": int(pool_meta["aasb_s2_count"]),
        "AASBS1": int(pool_meta["aasb_s1_count"]),
        "SASB": int(pool_meta["sasb_count"]),
        "GRI": int(pool_meta["gri_count"]),
        "total": int(pool_meta["total_items"]),
    }


def _auto_part_dir_from_manifest_name(input_name: str) -> Path | None:
    """
    Infer output dir from manifest filename:
      manifest_p2* -> data/part2
      manifest_p3* -> data/part3
      ...
    """
    m = re.search(r"manifest_p(\d+)", input_name.lower())
    if not m:
        stem = Path(input_name).stem.strip()
        return Path("data") / stem if stem else DEFAULT_OUT_DIR
    return Path("data") / f"part{m.group(1)}"


def main() -> None:
    root = ROOT
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    ap = argparse.ArgumentParser(description="Export per-PDF item template CSV from classified manifest.")
    ap.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT_MANIFEST)
    ap.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for per-report CSVs. If omitted, auto-selects data/partN for manifest_pN*, else data/part1.",
    )
    ap.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Summary CSV path. If omitted, follows out-dir/item_pool_summary.csv.",
    )
    args = ap.parse_args()

    df = read_csv_robust(args.input)

    input_name = args.input.name.lower()
    auto_out_dir = _auto_part_dir_from_manifest_name(input_name)

    out_dir = args.out_dir if args.out_dir is not None else auto_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if DEFAULT_WRITE_SUMMARY:
        if args.summary_csv is not None:
            summary_path = args.summary_csv
        elif args.out_dir is not None:
            summary_path = out_dir / "item_pool_summary.csv"
        else:
            summary_path = out_dir / "item_pool_summary.csv"
        summary_path = root / summary_path
    else:
        summary_path = None

    n_written = 0
    n_rows = 0
    total = len(df)
    summary_rows: list[dict[str, str | int]] = []

    fieldnames = list(
        row_for_item(
            {
                "company_id": "",
                "company_name": "",
                "asx_code": "",
                "report_year": "",
                "report_type": "",
                "file_name": "",
                "sasb_industry": "",
                "gri_sector": "",
            },
            {
                "Metric": "",
                "Framework": "",
                "Category": "",
                "Unit": "",
                "Code": "",
                "Topic": "",
                "Type": "",
                "ApplicabilityType": "",
            },
        ).keys()
    )

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        cid = _clean(row.get("company_id"))
        fname = _clean(row.get("file_name"))
        if not fname:
            print(f"[{idx}/{total}] skip (empty file_name)", flush=True)
            continue
        sasb = _clean(row.get("sasb_industry"))
        gri = _clean(row.get("gri_sector"))
        items, pool_meta = build_final_items(sasb, gri)

        meta = {
            "company_id": cid,
            "company_name": _clean(row.get("company_name")),
            "asx_code": _clean(row.get("asx_code")),
            "report_year": _clean(row.get("report_year")),
            "report_type": _clean(row.get("report_type")),
            "file_name": fname,
            "sasb_industry": sasb,
            "gri_sector": gri,
        }

        out_path = _csv_path_for_pdf(out_dir, fname)
        row_count = 0
        with out_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for it in items:
                if not isinstance(it, dict):
                    continue
                w.writerow(row_for_item(meta, it))
                row_count += 1
        n_written += 1
        n_rows += row_count
        summary_rows.append(_summary_row(cid, fname, pool_meta))
        pool_str = _pool_line(pool_meta)
        print(f"[{idx}/{total}] {cid} {fname}", flush=True)
        print(f"    {pool_str}", flush=True)
        print(f"    wrote {out_path} ({row_count} rows)", flush=True)

    if summary_path is not None and summary_rows:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8-sig", newline="") as sf:
            sw = csv.DictWriter(sf, fieldnames=list(SUMMARY_FIELDNAMES))
            sw.writeheader()
            for sr in summary_rows:
                sw.writerow({k: sr[k] for k in SUMMARY_FIELDNAMES})
        print(f"Summary: {summary_path.resolve()} ({len(summary_rows)} rows)", flush=True)

    print(
        f"Done. wrote={n_written} total_rows={n_rows} out_dir={out_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
