import argparse
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore

# Hide noisy pypdf parser warnings.
logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("pypdf._reader").setLevel(logging.ERROR)

# Config
DEFAULT_INPUT_MANIFEST = "manifest.csv"
DEFAULT_DATA_DIR = "data"
DEFAULT_FORCE_REASSESS = False
DEFAULT_SAVE_EVERY = 10


def _clean(v) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def _status_ok_to_assess(downloaded: str, file_name: str) -> bool:
    return (downloaded or "").strip().upper() == "Y" and bool((file_name or "").strip())


# Topic groups for ESG signal checks.
ESG_SIGNAL_GROUPS = {
    "general_esg": [
        "sustainability",
        "esg",
        "sustainability report",
        "sustainability disclosures",
        "climate report",
    ],
    "materiality": [
        "materiality",
        "material topics",
        "material issues",
    ],
    "australian_frameworks": [
        "asrs",
        "aasb s2",
        "ifrs s1",
        "ifrs s2",
        "issb",
        "tcfd",
    ],
    "climate_risk_strategy": [
        "climate-related risks",
        "climate-related opportunities",
        "scenario analysis",
        "transition plan",
        "transition risk",
        "physical risk",
        "risk management",
        "resilience",
    ],
    "governance": [
        "governance",
        "board oversight",
        "climate governance",
        "committee",
        "remuneration",
        "management oversight",
    ],
    "emissions_targets": [
        "emissions",
        "greenhouse gas",
        "scope 1",
        "scope 2",
        "scope 3",
        "net zero",
        "net-zero",
        "carbon",
        "co2e",
        "co2-e",
        "metrics and targets",
        "target",
        "baseline",
    ],
    "energy_resources": [
        "energy consumption",
        "energy use",
        "renewable energy",
        "decarbonisation",
        "decarbonization",
    ],
    "environment_other": [
        "water",
        "waste",
        "biodiversity",
    ],
    "social_supply_chain": [
        "modern slavery",
        "human rights",
        "supply chain",
        "indigenous",
        "traditional owners",
        "workforce",
        "diversity",
        "gender pay gap",
        "safety",
        "injury",
    ],
}


def _pick_technical_pages(n_pages: int) -> list[int]:
    """
    Pick pages to check basic text quality.
    - <=12 pages: use all
    - >12 pages: first 3 + middle 2 + last 2
    """
    if n_pages <= 0:
        return []
    if n_pages <= 12:
        return list(range(n_pages))
    mid = n_pages // 2
    idx = [0, 1, 2, mid, min(mid + 1, n_pages - 1), max(n_pages - 2, 0), n_pages - 1]
    return sorted(set(i for i in idx if 0 <= i < n_pages))


def _pick_esg_signal_pages(n_pages: int) -> list[int]:
    """
    Pick pages across the full report for ESG signals.
    Use more pages for longer reports, with a fixed cap.
    """
    if n_pages <= 0:
        return []

    if n_pages <= 40:
        return list(range(n_pages))
    elif n_pages <= 100:
        target = 25
    elif n_pages <= 200:
        target = 30
    elif n_pages <= 300:
        target = 35
    elif n_pages <= 500:
        target = 40
    else:
        target = 45

    step = max(n_pages // target, 1)
    idx = list(range(0, n_pages, step))[:target]

    mid = n_pages // 2
    idx.extend([
        0, 1, 2,
        max(mid - 1, 0), mid, min(mid + 1, n_pages - 1),
        max(n_pages - 3, 0), max(n_pages - 2, 0), n_pages - 1,
    ])

    return sorted(set(i for i in idx if 0 <= i < n_pages))


def _extract_text(reader, indices: Iterable[int]) -> tuple[str, int]:
    texts = []
    nonempty_pages = 0
    for i in indices:
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception:
            t = ""
        tt = t.strip()
        if tt:
            nonempty_pages += 1
        texts.append(t)
    return "\n".join(texts), nonempty_pages


def _table_like_pages_count(reader, indices: list[int]) -> int:
    """
    Check if a table likely runs across pages.
    """
    table_like = 0
    for i in indices:
        try:
            t = (reader.pages[i].extract_text() or "")
        except Exception:
            t = ""
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        if not lines:
            continue

        numeric_heavy = sum(1 for ln in lines if sum(ch.isdigit() for ch in ln) >= 6)
        if numeric_heavy >= 8:
            table_like += 1

    return table_like


def _count_signal_groups(text_lower: str) -> tuple[int, dict[str, int]]:
    """
    Return hit groups and hit counts.
    """
    group_hits: dict[str, int] = {}
    for group_name, terms in ESG_SIGNAL_GROUPS.items():
        hits = sum(1 for term in terms if term in text_lower)
        if hits > 0:
            group_hits[group_name] = hits
    return len(group_hits), group_hits


def _assess_pdf(pdf_path: Path) -> tuple[str, str, int]:
    """
    Return parse_status, quality_note, and esg_signal_score.
    """
    if PdfReader is None:
        return "failed", "", 0
    if not pdf_path.exists() or pdf_path.stat().st_size <= 0:
        return "failed", "", 0

    try:
        reader = PdfReader(str(pdf_path))
        n_pages = len(reader.pages)

        tech_indices = _pick_technical_pages(n_pages)
        esg_indices = _pick_esg_signal_pages(n_pages)

        tech_text, tech_nonempty_pages = _extract_text(reader, tech_indices)
        esg_text, _ = _extract_text(reader, esg_indices)
    except Exception:
        return "failed", "", 0

    # Layer 1: technical parseability (independent of report type).
    tech_chars = len(tech_text.strip())
    coverage = (tech_nonempty_pages / max(len(tech_indices), 1)) if tech_indices else 0.0

    if n_pages <= 0 or tech_chars < 120 or coverage < 0.2:
        return "failed", "", 0
    if n_pages < 6 or tech_chars < 900 or coverage < 0.45:
        parse_status = "poor"
    else:
        parse_status = "ok"

    # Layer 2: ESG usability signals.
    t = esg_text.lower()
    notes = []

    if t.count("see page") >= 5 or t.count("refer to page") >= 4:
        notes.append("page references hard to verify")

    if _table_like_pages_count(reader, esg_indices) >= 2:
        notes.append("tables span multiple pages")

    esg_signal_score, group_hits = _count_signal_groups(t)

    if esg_signal_score <= 2:
        notes.append("evidence sparse for key metrics")

    if (("tonnes" in t or "tons" in t) and ("kg" in t or "kilogram" in t)) or ("co2e" in t and "co2-e" in t):
        notes.append("units inconsistent across sections")

    if "restated" in t and ("prior year" in t or "previous year" in t):
        notes.append("cross-document inconsistency possible")

    if any(k in t for k in ["adjusted", "underlying", "normalised", "normalized"]) and "methodology" not in t:
        notes.append("calculation basis unclear")

    quality_note = "; ".join(dict.fromkeys(notes))[:400]
    return parse_status, quality_note, esg_signal_score


def _priority(report_type: str, parse_status: str, esg_signal_score: int) -> str:
    t = (report_type or "").strip().lower()
    s = (parse_status or "").strip().lower()

    if s != "ok":
        return "low"

    # Lower priority when ESG signals are too weak.
    if esg_signal_score <= 2:
        if "sustainability" in t or "esg" in t:
            return "medium"
        return "low"

    # Standalone sustainability / ESG reports
    if "sustainability" in t or "esg" in t:
        return "high"

    # Annual reports with clearly broad ESG coverage can also be high
    if "annual" in t:
        if esg_signal_score >= 5:
            return "high"
        return "medium"

    # Governance / other docs are usually supporting materials
    return "low"


def main() -> None:
    ap = argparse.ArgumentParser(description="Assess downloaded PDFs and fill parse_status/quality_note/priority.")
    ap.add_argument("-i", "--input", default=DEFAULT_INPUT_MANIFEST, help="Manifest CSV path")
    args = ap.parse_args()

    mf_path = Path(args.input)
    df = pd.read_csv(mf_path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    for c in [
        "report_year",
        "file_name",
        "pdf_downloaded",
        "parse_status",
        "quality_note",
        "priority",
        "report_type",
    ]:
        if c not in df.columns:
            df[c] = ""

    base_dir = Path(DEFAULT_DATA_DIR)
    processed = 0
    assessed = 0
    fail_marked = 0
    interrupted = False

    pending_idx = []
    for i, r in df.iterrows():
        downloaded = _clean(r.get("pdf_downloaded", ""))
        file_name = _clean(r.get("file_name", ""))
        if not _status_ok_to_assess(downloaded, file_name):
            pending_idx.append(i)
            continue
        if (not DEFAULT_FORCE_REASSESS) and _clean(r.get("parse_status", "")):
            continue
        pending_idx.append(i)

    total_pending = len(pending_idx)
    print(f"Pending assess rows: {total_pending}", flush=True)

    try:
        for i in pending_idx:
            r = df.loc[i]
            downloaded = _clean(r.get("pdf_downloaded", ""))
            file_name = _clean(r.get("file_name", ""))

            if not _status_ok_to_assess(downloaded, file_name):
                df.at[i, "parse_status"] = "failed"
                df.at[i, "priority"] = "low"
                df.at[i, "quality_note"] = ""
                fail_marked += 1
                processed += 1
                if DEFAULT_SAVE_EVERY > 0 and processed % DEFAULT_SAVE_EVERY == 0:
                    df.to_csv(mf_path, index=False, encoding="utf-8-sig")
                    print(
                        f"[progress] {processed}/{total_pending} processed | assessed={assessed} marked_failed={fail_marked} (saved manifest)",
                        flush=True,
                    )
                continue

            if (not DEFAULT_FORCE_REASSESS) and _clean(r.get("parse_status", "")):
                continue

            year = _clean(r.get("report_year", ""))
            if year.isdigit():
                pdf_path = base_dir / f"FY{year}" / file_name
            else:
                pdf_path = base_dir / file_name

            parse_status, quality_note, esg_signal_score = _assess_pdf(pdf_path)

            df.at[i, "parse_status"] = parse_status
            df.at[i, "quality_note"] = quality_note
            df.at[i, "priority"] = _priority(
                _clean(r.get("report_type", "")),
                parse_status,
                esg_signal_score,
            )
            assessed += 1
            processed += 1
            if DEFAULT_SAVE_EVERY > 0 and processed % DEFAULT_SAVE_EVERY == 0:
                df.to_csv(mf_path, index=False, encoding="utf-8-sig")
                print(
                    f"[progress] {processed}/{total_pending} processed | assessed={assessed} marked_failed={fail_marked} (saved manifest)",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\n[WARN] Interrupted by user. Saving current progress...", flush=True)

    df.to_csv(mf_path, index=False, encoding="utf-8-sig")
    print(f"Updated manifest: {mf_path}")
    print(
        f"Assess summary: processed={processed}/{total_pending}, assessed={assessed}, marked_failed={fail_marked}",
        flush=True,
    )
    if interrupted:
        print("Resume tip: rerun same command; assessed rows are already persisted.", flush=True)


if __name__ == "__main__":
    main()