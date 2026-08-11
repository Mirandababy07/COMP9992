import argparse
import re
from typing import Optional

import pandas as pd

# Config
DEFAULT_INPUT_CSV = "esg_report_links_v0.csv"
DEFAULT_OUTPUT_MANIFEST = "manifest.csv"


def _clean(v) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def _is_missing_url(v: str) -> bool:
    s = (v or "").strip().lower()
    return (not s) or s in {"not available", "na", "n/a", "none", "nan"}


def _pick_col(df: pd.DataFrame, exact: list[str], contains_all: list[str]) -> Optional[str]:
    cols = list(df.columns)
    lower_map = {c.lower().strip(): c for c in cols}
    for e in exact:
        if e.lower() in lower_map:
            return lower_map[e.lower()]

    for c in cols:
        lc = c.lower()
        if all(k in lc for k in contains_all):
            return c
    return None


def _norm_report_type(v: str) -> str:
    t = (v or "").strip().lower()
    if not t:
        return ""
    if any(k in t for k in ["sustainability", "esg", "impact report", "responsibility", "csr", "non-financial"]):
        return "sustainability"
    if any(k in t for k in ["annual", "integrated", "financial statement", "financial report", "4e"]):
        return "annual"
    if any(k in t for k in ["governance", "modern slavery", "4g"]):
        return "governance"
    return re.sub(r"\s+", " ", t)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert esg_report_links_v0.csv to base manifest.csv")
    ap.add_argument("-i", "--input", default=DEFAULT_INPUT_CSV, help="Input wide CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    c_company_id = _pick_col(df, ["company_id"], ["company", "id"])
    c_asx = _pick_col(df, ["asx_code"], ["asx", "code"])
    c_company = _pick_col(df, ["company_name"], ["company", "name"])
    c_industry = _pick_col(df, ["gics_industry_group"], ["gics", "industry"])

    c_2024_type = _pick_col(df, ["FY2024_report_type", "fy24_report_type"], ["fy2024", "report_type"])
    c_2024_url = _pick_col(df, ["FY2024_pdf_url", "FY2024_URL"], ["fy2024", "url"])
    c_2025_type = _pick_col(df, ["FY2025_report_type", "fy25_report_type"], ["fy2025", "report_type"])
    c_2025_url = _pick_col(df, ["FY2025_pdf_url", "FY2025_URL"], ["fy2025", "url"])

    required = [c_company_id, c_asx, c_company]
    if any(c is None for c in required):
        raise RuntimeError("Missing required columns: company_id/asx_code/company_name")

    rows = []
    seen = set()
    for _, r in df.iterrows():
        company_id = _clean(r.get(c_company_id, ""))
        asx_code = _clean(r.get(c_asx, ""))
        company_name = _clean(r.get(c_company, ""))
        industry = _clean(r.get(c_industry, "")) if c_industry else ""

        for year, c_type, c_url in [
            (2024, c_2024_type, c_2024_url),
            (2025, c_2025_type, c_2025_url),
        ]:
            if not c_url:
                continue
            pdf_url = _clean(r.get(c_url, ""))
            if _is_missing_url(pdf_url):
                continue
            report_type = _norm_report_type(_clean(r.get(c_type, ""))) if c_type else ""
            if not report_type:
                report_type = "other"
            key = (company_id, asx_code, str(year), pdf_url)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "company_id": company_id,
                    "asx_code": asx_code,
                    "company_name": company_name,
                    "gics_industry_group": industry,
                    "report_year": str(year),
                    "report_type": report_type,
                    "pdf_url": pdf_url,
                    "pdf_downloaded": "N",
                    "file_name": "",
                    "parse_status": "",
                    "quality_note": "",
                    "priority": "",
                }
            )

    out_df = pd.DataFrame(
        rows,
        columns=[
            "company_id",
            "asx_code",
            "company_name",
            "gics_industry_group",
            "report_year",
            "report_type",
            "pdf_url",
            "pdf_downloaded",
            "file_name",
            "parse_status",
            "quality_note",
            "priority",
        ],
    )
    out_df.to_csv(DEFAULT_OUTPUT_MANIFEST, index=False, encoding="utf-8-sig")
    print(f"Done: {DEFAULT_OUTPUT_MANIFEST} ({len(out_df)} rows)")


if __name__ == "__main__":
    main()

