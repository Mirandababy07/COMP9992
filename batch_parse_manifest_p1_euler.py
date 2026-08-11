#!/usr/bin/env python3
"""Standalone Euler batch parser (no dependency on batch_parse_manifest_p1.py)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import csv
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None  # type: ignore

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from comp9991_euler.non_hippo_retriever import EulerNonHippoRetriever
from comp9991_euler.pdf_report import excerpt_from_segment_ids, format_evidence_pool, pages_to_report_content

DEFAULT_MANIFEST = Path("manifest_p1_classified_v1.csv")
DEFAULT_PROMPT = Path("prompt_v7_api.txt")
AASB_S1_ALL = Path("standards/AASB_metrics/AASBS1_all.json")
AASB_S2_ALL = Path("standards/AASB_metrics/AASBS2_all.json")
SASB_MANIFEST = Path("standards/SASB_metrics/manifest.json")
GRI_DIR = Path("standards/gri_metrics")

GRI_FILE_MAP = {
    "GRI_11": "oil_and_gas_sector_all.json",
    "GRI_12": "coal_sector_all.json",
    "GRI_13": "agriculture_aquaculture_and_fishing_sectors_all.json",
    "GRI_14": "mining_sector_all.json",
}

PROVIDER_DEFAULT_BASE = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}

# Runtime/config constants (moved from CLI flags)
CFG_PROVIDER = "openai"
CFG_MODEL = os.environ.get("OPENAI_MODEL", "").strip() or None
CFG_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip() or None
CFG_API_KEY_ENV = "OPENAI_API_KEY"
CFG_EMBED_MODEL = "text-embedding-v4"
CFG_EMBED_BASE_URL = os.environ.get("OPENAI_EMBED_BASE_URL", "").strip() or None
CFG_PARSE_RETRY_MODEL = os.environ.get("OPENAI_PARSE_RETRY_MODEL", "").strip() or None
CFG_REVIEW_MODEL = os.environ.get("OPENAI_REVIEW_MODEL", "").strip() or None
CFG_REVIEWER_MODEL = os.environ.get("OPENAI_REVIEWER_MODEL", "").strip() or None

CFG_OUT_CSV_DIR = Path("outputs/parsed_csv")
CFG_DATA_DIR = Path("data")
CFG_ITEMS_DIR = Path("data/part1")
CFG_ITEMS_FALLBACK_DIRS: tuple[Path, ...] = (Path("data/part2"),)
CFG_QC_OUT_DIR = Path("outputs/qc_reports")
CFG_RAW_LLM_DIR = Path("outputs/_raw_llm_euler")
CFG_NON_HIPPO_EMB_CACHE_DIR = Path("outputs/_non_hippo_emb_cache")

CFG_CHUNK_SIZE = 2
CFG_MAX_CHARS = 26000
CFG_MAX_TOKENS = 2600
CFG_SLEEP_SEC = 0.0
CFG_SCAN_PAGES = 0

CFG_TOP_PAGES_PER_CHUNK = 12        # Maximum initial candidate pages/chunks per chunk.
CFG_PARSE_RETRY_MAX_TOKENS = 3200   # Token limit for per-item retry.
CFG_EVIDENCE_POOL_SIZE = 8          # Final candidate evidence pool size shown to the model.
CFG_SNIPPET_CHARS = 1200            # Maximum characters kept for each evidence snippet.
CFG_REVIEW_TOP_PAGES = 28           # Max pages reviewed during strict-review / reviewer reranking.
CFG_REVIEW_MAX_ITEMS = 120          # Max items allowed into re-review / retry for one report.

DISCLOSURE_LEVELS = {
    "high_quality_disclosed",
    "disclosed",
    "partially_disclosed",
    "not_disclosed",
    "not_expected",
    "n/a",
}


STANDARD_OUTPUT_COLUMNS: tuple[str, ...] = (
    "company_id",
    "company_name",
    "asx_code",
    "report_year",
    "report_type",
    "file_name",
    "sasb_industry",
    "gri_sector",
    "Metric",
    "Framework",
    "Category",
    "Unit",
    "Code",
    "Topic",
    "Type",
    "ApplicabilityType",
    "Value",
    "ReportUnit",
    "Page",
    "Context",
    "EvidenceType",
    "Expected",
    "ExpectedRationale",
    "Disclosure",
    "Confidence",
    "Depth_DefinitionPresent",
    "Depth_BoundaryPresent",
    "Depth_MethodPresent",
    "Depth_DisaggregationPresent",
    "Quant_BaselinePresent",
    "Quant_TargetPresent",
    "Quant_TimeSeriesPresent",
    "Accuracy_InternalConsistencyPresent",
    "Accuracy_ExternalAssurancePresent",
    "Comp_StandardizedMetricPresent",
    "Comp_TimeSeriesPresent",
    "DisclosureRationale",
    "CoverageNote",
    "DepthNote",
    "QuantNote",
    "AccuracyNote",
    "ComparabilityNote",
    "evaluation_status",
    "ParseNote",
    "review_status",
)

OUTPUT_ALIAS_TO_CANONICAL: dict[str, str] = {
    # Keep alias support intentionally narrow and explicit.
    "parsenote": "ParseNote",
    "reviewstatus": "review_status",
    "evaluationstatus": "evaluation_status",
    "disclosurerationale": "DisclosureRationale",
    "coveragenote": "CoverageNote",
    "depthnote": "DepthNote",
    "quantnote": "QuantNote",
    "accuracynote": "AccuracyNote",
    "comparabilitynote": "ComparabilityNote",
}

ALIAS_FALLBACK_TARGETS: tuple[str, ...] = (
    "ParseNote",
    "review_status",
    "evaluation_status",
    "DisclosureRationale",
    "CoverageNote",
    "DepthNote",
    "QuantNote",
    "AccuracyNote",
    "ComparabilityNote",
)

FROZEN_METADATA_FIELDS: tuple[str, ...] = (
    "company_id",
    "company_name",
    "asx_code",
    "report_year",
    "report_type",
    "file_name",
    "sasb_industry",
    "gri_sector",
)

HIGH_RISK_L1_TERMS = [
    # governance / strategy boundary / remuneration linkage
    "governance",
    "major transaction",
    "trade-off",
    "remuneration",
    "oversight of strategy",
    # financial impact / scenario / resilience
    "financial impact",
    "financial effect",
    "scenario",
    "resilience",
    # metrics / targets boundary
    "scope 1",
    "scope 2",
    "scope 3",
    "base year",
    "boundary",
    "method change",
    "methodology change",
    "transition plan",
    "internal carbon",
    "carbon credit",
    "offset",
    # method / basis / assurance
    "estimation",
    "assumption",
    "reporting basis",
    "assurance",
    # sector specific
    "tailings",
    "closure",
    "rehabilitation",
    "financed emissions",
]

HIGH_RISK_L2_FUZZY_TERMS = [
    "strategy",
    "process",
    "considered",
    "integration",
    "oversight",
    "policy",
    "framework",
]

# Second-pass retrieval: steer embedding query toward method/boundary/quant qualifiers.
NARROW_QUERY_BOOST = (
    "method methodology boundary scope baseline target assurance verification "
    "time horizon financial effect risk management remuneration linkage "
    "scenario resilience trade-off governance major transaction estimation assumption"
)

_QUALIFIER_HINTS: dict[str, tuple[str, ...]] = {
    "governance": ("oversight", "management", "skills", "competencies", "remuneration"),
    "board": ("oversight", "committee", "management", "competencies"),
    "strategy": ("transition plan", "resilience", "scenario", "time horizon", "trade-off"),
    "transition": ("transition plan", "target", "baseline", "time horizon"),
    "risk": ("risk management", "boundary", "methodology", "assumption"),
    "financial": ("financial effect", "value", "year", "table"),
    "quantitative": ("value", "metric", "target", "baseline", "unit", "year", "table"),
    "metric": ("value", "unit", "year", "table", "methodology"),
    "method": ("methodology", "assumption", "basis", "assurance", "boundary", "scope"),
    "boundary": ("scope", "boundary", "methodology", "basis"),
    "scope": ("scope", "boundary", "methodology", "assurance"),
    "assurance": ("assurance", "basis", "methodology"),
}

_DISCLOSURE_STRENGTH: dict[str, int] = {
    "not_disclosed": 0,
    "not_expected": 0,
    "n/a": 0,
    "partially_disclosed": 1,
    "disclosed": 2,
    "high_quality_disclosed": 3,
}


def _clean(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    return str(v).strip()


def load_env_if_present(path: Path) -> None:
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=str(path), override=False)
        return
    except Exception:
        pass
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[len("export ") :].strip()
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def read_csv_robust(path: Path) -> pd.DataFrame:
    last: Exception | None = None
    for enc in ["utf-8-sig", "utf-8", "gb18030", "latin1"]:
        for eng in ["c", "python"]:
            try:
                return pd.read_csv(path, dtype=str, encoding=enc, engine=eng).fillna("")
            except Exception as e:
                last = e
    raise RuntimeError(f"Failed to read CSV: {path} ({last})")


def resolve_chat_url(provider: str, base_url_cli: str | None) -> str:
    base = (base_url_cli or os.environ.get("OPENAI_BASE_URL", "").strip()).rstrip("/")
    if base:
        return base if base.endswith("/chat/completions") else base + "/chat/completions"
    b = PROVIDER_DEFAULT_BASE.get(provider, PROVIDER_DEFAULT_BASE["openai"]).rstrip("/")
    return b + "/chat/completions"


def resolve_model_chain(cli_model: str | None) -> list[str]:
    primary = (cli_model or "").strip() or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4.1-mini"
    fallback = os.environ.get("OPENAI_FALLBACK_MODELS", "")
    out = [primary]
    for m in fallback.split(","):
        mm = m.strip()
        if mm and mm not in out:
            out.append(mm)
    return out


def should_rotate(code: int, text: str) -> bool:
    t = (text or "").lower()
    if code in (402, 408, 409, 425, 429, 500, 502, 503, 504):
        return True
    return any(
        k in t
        for k in [
            "insufficient_quota",
            "quota",
            "rate limit",
            "rate_limit",
            "throttl",
            "model_not_found",
            "unsupported model",
            "service unavailable",
            "balance",
            "insufficient",
        ]
    )


def call_llm_once(
    prompt: str,
    *,
    provider: str,
    model: str,
    api_key: str,
    chat_url: str,
    max_tokens: int,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    if provider not in PROVIDER_DEFAULT_BASE:
        raise ValueError(f"Unsupported provider: {provider}")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1, "max_tokens": max_tokens}
    r = requests.post(chat_url, headers=headers, json=payload, timeout=timeout_sec)
    body = (r.text or "")[:1200]
    if r.status_code != 200:
        raise RuntimeError(f"LLM_HTTP_{r.status_code}:{body}")
    try:
        return r.json()
    except Exception as e:
        raise RuntimeError(f"LLM_HTTP_{r.status_code}:invalid_json:{body}") from e


def call_llm_with_fallbacks(
    prompt: str,
    *,
    provider: str,
    models: list[str],
    api_key: str,
    chat_url: str,
    max_tokens: int,
    timeout_retries: int = 2,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for m in models:
        for attempt in range(timeout_retries + 1):
            try:
                return call_llm_once(
                    prompt,
                    provider=provider,
                    model=m,
                    api_key=api_key,
                    chat_url=chat_url,
                    max_tokens=max_tokens,
                    timeout_sec=timeout_sec,
                )
            except requests.Timeout as e:
                last_exc = RuntimeError(f"LLM_TIMEOUT:{e!s}")
                if attempt < timeout_retries:
                    backoff = 2**attempt
                    print(f"[LLM] timeout on model={m}, retry {attempt+1}/{timeout_retries} after {backoff}s", flush=True)
                    time.sleep(backoff)
                    continue
                break
            except RuntimeError as e:
                last_exc = e
                mm = re.match(r"LLM_HTTP_(\d+):", str(e))
                code = int(mm.group(1)) if mm else 0
                tail = str(e).split(":", 1)[-1]
                if not should_rotate(code, tail):
                    raise
                break
    if last_exc:
        raise last_exc
    raise RuntimeError("No model available")


def pick_content(resp: dict[str, Any]) -> str:
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return ""


def pick_usage(resp: dict[str, Any]) -> dict[str, int]:
    usage = resp.get("usage") if isinstance(resp, dict) else None
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def pick_resp_model(resp: dict[str, Any]) -> str:
    if not isinstance(resp, dict):
        return ""
    m = resp.get("model")
    if m is None:
        return ""
    return str(m).strip()


def apply_parse_model_retry(
    prompt: str,
    *,
    resp: dict[str, Any],
    raw_text: str,
    arr: list[dict[str, Any]],
    parse_retry_model: str,
    provider: str,
    api_key: str,
    chat_url: str,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], str, dict[str, Any], dict[str, int]]:
    """Retry once with a dedicated model when JSON parsing fails."""
    zero_u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prm = (parse_retry_model or "").strip()
    if arr or not prm:
        return arr, raw_text, resp, zero_u
    if pick_resp_model(resp) == prm:
        return arr, raw_text, resp, zero_u
    try:
        resp2 = call_llm_once(
            prompt,
            provider=provider,
            model=prm,
            api_key=api_key,
            chat_url=chat_url,
            max_tokens=max_tokens,
        )
        raw2 = pick_content(resp2)
        arr2 = extract_json_array(raw2)
        u = pick_usage(resp2)
        print(f"[LLM] JSON parse failed; retried with parse-retry model: {prm}", flush=True)
        return arr2, raw2, resp2, u
    except Exception as e:
        print(f"[LLM] parse-retry model {prm} request failed: {e}", flush=True)
        return arr, raw_text, resp, zero_u


def extract_json_array(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    raw = text.strip()
    fence = re.search(r"```(?:json)?(.*?)```", raw, flags=re.S | re.I)
    if fence:
        raw = fence.group(1).strip()
    def _decode_payload(s: str) -> list[dict[str, Any]]:
        arr = json.loads(s)
        if isinstance(arr, list):
            return [x for x in arr if isinstance(x, dict)]
        if isinstance(arr, dict):
            for k in ("items", "results", "data", "rows", "output"):
                v = arr.get(k)
                if isinstance(v, list):
                    return [x for x in v if isinstance(x, dict)]
        return []
    try:
        return _decode_payload(raw)
    except Exception:
        pass

    # Soft repair for common malformed JSON where inner quotes in string values
    # are not escaped, e.g. ... "text with "quoted phrase" inside" ...
    repaired = re.sub(r'(?<=[\u4e00-\u9fffA-Za-z0-9])"(?=[\u4e00-\u9fffA-Za-z0-9])', r"\\\"", raw)
    try:
        return _decode_payload(repaired)
    except Exception:
        pass
    m = re.search(r"\[(.*)\]", raw, flags=re.S)
    if not m:
        return []
    try:
        arr = json.loads("[" + m.group(1) + "]")
        return [x for x in arr if isinstance(x, dict)] if isinstance(arr, list) else []
    except Exception:
        return []


def _row_rank_for_dedup(r: dict[str, Any]) -> tuple[int, int, int, int]:
    """Rank rows for same Code. Higher is better."""
    status = _clean(r.get("evaluation_status")).lower()
    ok = 1 if status == "ok" else 0
    # Prefer rows with evidence/pages/context, then higher confidence.
    pages = r.get("Page")
    ctx = r.get("Context")
    has_page = 1 if isinstance(pages, list) and len(pages) > 0 and any(_clean(x) for x in pages) else 0
    has_ctx = 1 if isinstance(ctx, list) and len(ctx) > 0 and any(_clean(x) for x in ctx) else 0
    try:
        conf = int(float(r.get("Confidence") or 0))
    except Exception:
        conf = 0
    return (ok, has_page, has_ctx, conf)


def load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []


def _normalize_sasb_industry_key(label: str) -> str:
    s = (label or "").strip()
    return s.replace(" _ ", " – ") if " _ " in s else s


def build_final_items(sasb_industry: str, gri_sector: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    s1 = load_json_list(AASB_S1_ALL)
    s2 = load_json_list(AASB_S2_ALL)

    sasb_manifest = json.loads(SASB_MANIFEST.read_text(encoding="utf-8"))
    file_map = sasb_manifest.get("semi_industry_to_file") or {}
    sasb_key = _normalize_sasb_industry_key(sasb_industry)
    sasb_file = file_map.get(sasb_key) or file_map.get(sasb_industry)
    sasb_items = load_json_list(SASB_MANIFEST.parent / sasb_file) if sasb_file else []

    gri_items: list[dict[str, Any]] = []
    gri_file = ""
    if gri_sector in GRI_FILE_MAP:
        gri_file = GRI_FILE_MAP[gri_sector]
        gri_items = load_json_list(GRI_DIR / gri_file)

    items = s2 + s1 + sasb_items + gri_items
    meta = {
        "aasb_s2_count": len(s2),
        "aasb_s1_count": len(s1),
        "sasb_count": len(sasb_items),
        "sasb_file": sasb_file or "",
        "gri_count": len(gri_items),
        "gri_file": gri_file,
        "total_items": len(items),
    }
    return items, meta


def _items_source_for_dir(items_dir: Path) -> str:
    name = items_dir.name.lower()
    if name == "part1":
        return "part1_csv"
    if name == "part2":
        return "part2_csv"
    return "items_csv"


def load_items_from_company_csv(
    items_dir: Path,
    row: pd.Series,
    *,
    extra_dirs: Sequence[Path] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    file_name = _clean(row.get("file_name"))
    if not file_name:
        return None
    csv_name = Path(file_name).with_suffix(".csv").name
    dirs_to_try: list[Path] = [items_dir]
    for d in extra_dirs:
        if d not in dirs_to_try:
            dirs_to_try.append(d)
    for d in dirs_to_try:
        csv_path = d / csv_name
        if not csv_path.exists():
            continue
        df = read_csv_robust(csv_path)
        items = df.to_dict(orient="records")
        return items, {
            "items_source": _items_source_for_dir(d),
            "items_csv": str(csv_path),
            "total_items": len(items),
        }
    return None


def pdf_path_for_row(data_dir: Path, report_year: str, file_name: str) -> Path:
    y = _clean(report_year)
    folder = f"FY{y}" if y.isdigit() else "unknown"
    return data_dir / folder / _clean(file_name)


def load_pdf_page_texts(pdf_path: Path, scan_pages: int) -> tuple[dict[int, str], str | None]:
    if not pdf_path.exists():
        return {}, "missing_pdf"
    if PdfReader is None:
        return {}, "pypdf_unavailable"
    try:
        reader = PdfReader(str(pdf_path))
    except Exception:
        return {}, "pdf_open_failed"
    out: dict[int, str] = {}
    n_pages = len(reader.pages)
    limit = n_pages if scan_pages <= 0 else min(n_pages, scan_pages)
    for i in range(limit):
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception:
            t = ""
        out[i + 1] = t
    if not any((t or "").strip() for t in out.values()):
        return out, "no_extractable_text"
    return out, None


def chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def placeholder_results_for_chunk(chunk: list[dict[str, Any]], *, note: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in chunk:
        base = dict(it)
        # Conservative defaults for parse_failed placeholders.
        # Preserve Expected/ExpectedRationale from the template if present.
        expected0 = _clean(base.get("Expected"))
        if not expected0:
            # Keep the schema stable even when parsing fails.
            app = _clean(base.get("ApplicabilityType")).lower()
            if app in ("mandatory", "non_mandatory", ""):
                expected0 = "expected"
            else:
                expected0 = "expected"
        base["Expected"] = expected0
        base["ExpectedRationale"] = _clean(base.get("ExpectedRationale"))
        base.update(
            {
                "Value": None,
                "ReportUnit": None,
                "Page": [],
                "Context": [],
                "EvidenceType": "none",
                "Disclosure": "not_disclosed",
                "Confidence": 0,
                # Default all signals to 0.
                "Depth_DefinitionPresent": 0,
                "Depth_BoundaryPresent": 0,
                "Depth_MethodPresent": 0,
                "Depth_DisaggregationPresent": 0,
                "Quant_BaselinePresent": 0,
                "Quant_TargetPresent": 0,
                "Quant_TimeSeriesPresent": 0,
                "Accuracy_InternalConsistencyPresent": 0,
                "Accuracy_ExternalAssurancePresent": 0,
                "Comp_StandardizedMetricPresent": 0,
                "Comp_TimeSeriesPresent": 0,
                # Keep note fields empty.
                "DisclosureRationale": "",
                "CoverageNote": "",
                "DepthNote": "",
                "QuantNote": "",
                "AccuracyNote": "",
                "ComparabilityNote": "",
                "evaluation_status": "parse_failed",
                "ParseNote": note or "Parse failed: LLM did not return valid JSON; conservative defaults applied.",
            }
        )
        out.append(base)
    return out


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", _clean(s)) or "unknown"


def checkpoint_file(checkpoint_dir: Path, company_id: str, file_name: str) -> Path:
    return checkpoint_dir / f"{_safe_name(company_id)}__{_safe_name(file_name)}.checkpoint.json"


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_raw_llm_text(
    out_dir: Path,
    *,
    company_id: str,
    file_name: str,
    chunk_idx: int,
    phase: str,
    model_chain: list[str],
    text: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{_safe_name(company_id)}__{_safe_name(file_name)}__chunk_{chunk_idx:04d}__{_safe_name(phase)}.txt"
    header = (
        f"company_id={company_id}\n"
        f"file_name={file_name}\n"
        f"chunk_index={chunk_idx}\n"
        f"phase={phase}\n"
        f"models={','.join(model_chain)}\n"
        "----\n"
    )
    f.write_text(header + (text or ""), encoding="utf-8")


def keywords_from_item_chunk(chunk: list[dict[str, Any]]) -> list[str]:
    bag: set[str] = set()
    for it in chunk:
        for k in ("Metric", "Topic", "Code", "Type", "Framework"):
            v = _clean(it.get(k)).lower()
            for tok in re.findall(r"[a-z][a-z0-9]{2,}", v):
                bag.add(tok)
    return list(bag)[:120]


def chunk_query_text(chunk: list[dict[str, Any]]) -> str:
    kws = keywords_from_item_chunk(chunk)
    if kws:
        return " ".join(kws[:48])
    parts: list[str] = []
    for it in chunk[:5]:
        for k in ("Metric", "Topic", "Code", "Type"):
            v = it.get(k)
            if v:
                parts.append(str(v))
    blob = " ".join(parts).strip()
    return (blob[:800] if blob else "ESG disclosure metrics").strip()


def _item_text_blob(item: dict[str, Any]) -> str:
    return " ".join(
        _clean(item.get(k)).lower() for k in ("Metric", "Topic", "Category", "Code", "Type", "Framework")
    )


def qualifier_terms_from_chunk(chunk: list[dict[str, Any]]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for it in chunk:
        blob = _item_text_blob(it)
        for key, hints in _QUALIFIER_HINTS.items():
            if key in blob:
                for h in hints:
                    if h not in seen:
                        seen.add(h)
                        terms.append(h)
    return terms[:40]


def expanded_query_for_chunk(chunk: list[dict[str, Any]]) -> str:
    base = chunk_query_text(chunk)
    quals = qualifier_terms_from_chunk(chunk)
    if not quals:
        return base
    return f"{base} {' '.join(quals)}".strip()[:2000]


def narrow_query_for_chunk(chunk: list[dict[str, Any]]) -> str:
    base = expanded_query_for_chunk(chunk)
    return f"{base} {NARROW_QUERY_BOOST}".strip()[:2000]


def item_blob_high_risk_precheck(item: dict[str, Any]) -> bool:
    """True if item text matches high-risk topics (before disclosure judgement)."""
    blob = " ".join(
        _clean(item.get(k)).lower() for k in ("Framework", "Topic", "Metric", "Code", "Category")
    )
    if any(t in blob for t in HIGH_RISK_L1_TERMS):
        return True
    fw = _clean(item.get("Framework")).upper()
    if fw in ("SASB", "GRI") and _clean(item.get("Category")).lower() == "quantitative":
        return True
    if fw in ("SASB", "GRI") and "environment" in blob:
        return True
    return False


def chunk_has_high_risk_item(chunk: list[dict[str, Any]]) -> bool:
    return any(item_blob_high_risk_precheck(it) for it in chunk)


def merge_segment_ids_ordered(primary: list[str], extra: list[str], cap: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for sid in primary + extra:
        if sid in seen:
            continue
        seen.add(sid)
        out.append(sid)
        if len(out) >= cap:
            break
    return out


def _segment_index(report_rc: Any) -> dict[str, Any]:
    return {str(getattr(s, "segment_id", "")): s for s in list(getattr(report_rc.document_content, "segments", []) or [])}


def _is_table_like_text(t: str) -> bool:
    s = _clean(t)
    if not s:
        return False
    if "|" in s:
        return True
    if re.search(r"\b(?:table|tco2e|scope\s*[123]|mwh|gwh|tonnes?|kg|%|\$)\b", s.lower()):
        return True
    num_cnt = len(re.findall(r"\d+(?:[.,]\d+)?", s))
    return num_cnt >= 5


def diversify_segment_ids(report_rc: Any, ids: list[str], cap: int) -> list[str]:
    """
    Keep candidate diversity:
    - prefer page coverage first
    - keep both text-like and table-like evidence when possible
    - avoid overloading a single page (soft cap 2)
    """
    cap = max(1, int(cap))
    seg_by_id = _segment_index(report_rc)
    unique_ids: list[str] = []
    seen: set[str] = set()
    for sid in ids:
        if sid and sid not in seen:
            seen.add(sid)
            unique_ids.append(sid)
    if not unique_ids:
        return []

    page_seen: set[int] = set()
    page_count: dict[int, int] = {}
    picked: list[str] = []
    rest: list[str] = []
    table_pool: list[str] = []
    text_pool: list[str] = []

    for sid in unique_ids:
        seg = seg_by_id.get(sid)
        if not seg:
            continue
        p = int(getattr(seg, "page_number", 0) or 0)
        page_count[p] = page_count.get(p, 0)
        body = _clean(getattr(seg, "content", ""))
        if _is_table_like_text(body):
            table_pool.append(sid)
        else:
            text_pool.append(sid)

    # Pass 1: one per new page in original order.
    for sid in unique_ids:
        seg = seg_by_id.get(sid)
        if not seg:
            continue
        p = int(getattr(seg, "page_number", 0) or 0)
        if p not in page_seen:
            picked.append(sid)
            page_seen.add(p)
            page_count[p] = page_count.get(p, 0) + 1
        else:
            rest.append(sid)
        if len(picked) >= cap:
            return picked[:cap]

    # Pass 2: ensure table/text diversity if we have room.
    def _try_pick(pool: list[str]) -> None:
        for sid in pool:
            if sid in picked:
                continue
            seg = seg_by_id.get(sid)
            if not seg:
                continue
            p = int(getattr(seg, "page_number", 0) or 0)
            if page_count.get(p, 0) >= 2:
                continue
            picked.append(sid)
            page_count[p] = page_count.get(p, 0) + 1
            break

    if len(picked) < cap:
        _try_pick(table_pool)
    if len(picked) < cap:
        _try_pick(text_pool)

    # Pass 3: fill remaining slots with soft per-page cap.
    for sid in rest + unique_ids:
        if len(picked) >= cap:
            break
        if sid in picked:
            continue
        seg = seg_by_id.get(sid)
        if not seg:
            continue
        p = int(getattr(seg, "page_number", 0) or 0)
        if page_count.get(p, 0) >= 2:
            continue
        picked.append(sid)
        page_count[p] = page_count.get(p, 0) + 1

    # Pass 4: backfill by original relevance order even if a page already has 2.
    # This preserves recall when strongest complementary evidence concentrates on one page.
    for sid in unique_ids:
        if len(picked) >= cap:
            break
        if sid in picked:
            continue
        picked.append(sid)
    return picked[:cap]


def dynamic_top_pages_for_chunk(chunk: list[dict[str, Any]], base_top_pages: int) -> int:
    base = max(1, int(base_top_pages))
    has_quant = any(_clean(it.get("Category")).lower() == "quantitative" for it in chunk)
    has_high = chunk_has_high_risk_item(chunk)

    has_boundary_like = False
    for it in chunk:
        blob = _item_text_blob(it)
        if any(
            x in blob
            for x in ("boundary", "scope", "method", "methodology", "assurance", "scenario", "resilience")
        ):
            has_boundary_like = True
            break

    k = min(base, 12) if base > 12 else base
    k = max(k, 10)
    if has_high:
        k += 4
    if has_quant:
        k += 6
    if has_boundary_like:
        k += 2
    return min(k, 24)


def _disclosure_strength(d: str) -> int:
    return _DISCLOSURE_STRENGTH.get(_clean(d).lower(), 0)


def _tier_from_strength(s: int) -> str:
    return {0: "not_disclosed", 1: "partially_disclosed", 2: "disclosed", 3: "high_quality_disclosed"}.get(
        max(0, min(3, s)), "not_disclosed"
    )


def cap_disclosure_to_tier(row: dict[str, Any], max_tier: str) -> dict[str, Any]:
    """Lower Disclosure strength to at most max_tier (conservative)."""
    cur = _clean(row.get("Disclosure")).lower()
    mt = _clean(max_tier).lower()
    if cur not in DISCLOSURE_LEVELS or mt not in DISCLOSURE_LEVELS:
        return row
    cs = _disclosure_strength(cur)
    ms = _disclosure_strength(mt)
    ns = min(cs, ms)
    new_tier = _tier_from_strength(ns)
    if new_tier == cur:
        return row
    out = dict(row)
    out["Disclosure"] = new_tier
    prev = _clean(out.get("ParseNote"))
    out["ParseNote"] = f"{prev} reviewer_gate: capped toward {mt} -> {new_tier}.".strip()
    if new_tier == "not_disclosed":
        out["EvidenceType"] = "none"
        out["Page"] = []
        out["Context"] = []
    return out


def make_prompt(base_prompt: str, row: pd.Series, item_chunk: list[dict[str, Any]], report_text: str) -> str:
    payload = json.dumps(item_chunk, ensure_ascii=False, indent=2)
    return (
        base_prompt
        + "\n\n## Output format hard constraints\n"
        + "- Return ONLY one valid JSON array; no markdown fences, no commentary.\n"
        + '- Do not use unescaped double quotes inside JSON string values; avoid inner quotes or use single quotes.\n'
        + '- Page must be a JSON array (e.g. [\"96\",\"32\"]), not a semicolon-joined string.\n'
        + '- Context must be a JSON array aligned with Page; do not join with |||.\n'
        + "- Use null (JSON null) for missing Value/ReportUnit, never string \"null\".\n"
        + "\n\n## Company Metadata\n"
        + f"- company_id: {_clean(row.get('company_id'))}\n- company_name: {_clean(row.get('company_name'))}\n"
        + f"- asx_code: {_clean(row.get('asx_code'))}\n- report_year: {_clean(row.get('report_year'))}\n"
        + f"- report_type: {_clean(row.get('report_type'))}\n- sasb_industry: {_clean(row.get('sasb_industry'))}\n"
        + f"- gri_sector: {_clean(row.get('gri_sector'))}\n"
        + "\n## Item chunk to evaluate (JSON array)\n"
        + payload
        + "\n\n## Report excerpt\n"
        + report_text
    )


def make_prompt_with_evidence_pool(
    base_prompt: str,
    row: pd.Series,
    item_chunk: list[dict[str, Any]],
    pool_markdown: str,
) -> str:
    """Single-call mode: candidate pool replaces concatenated excerpt."""
    payload = json.dumps(item_chunk, ensure_ascii=False, indent=2)
    return (
        base_prompt
        + "\n\n## Output format hard constraints\n"
        + "- Return ONLY one valid JSON array; no markdown fences, no commentary.\n"
        + '- Do not use unescaped double quotes inside JSON string values; avoid inner quotes or use single quotes.\n'
        + '- Page must be a JSON array (e.g. [\"96\",\"32\"]), not a semicolon-joined string.\n'
        + '- Context must be a JSON array aligned with Page; do not join with |||.\n'
        + "- Use null (JSON null) for missing Value/ReportUnit, never string \"null\".\n"
        + "\n## Evidence workflow\n"
        + "- First compare candidates (C1, C2, …); pick the 1–3 most **direct** quotes for each item.\n"
        + "- Prefer exact verbatim spans from the chosen candidate(s); align Page with segment page numbers.\n"
        + "\n\n## Company Metadata\n"
        + f"- company_id: {_clean(row.get('company_id'))}\n- company_name: {_clean(row.get('company_name'))}\n"
        + f"- asx_code: {_clean(row.get('asx_code'))}\n- report_year: {_clean(row.get('report_year'))}\n"
        + f"- report_type: {_clean(row.get('report_type'))}\n- sasb_industry: {_clean(row.get('sasb_industry'))}\n"
        + f"- gri_sector: {_clean(row.get('gri_sector'))}\n"
        + "\n## Item chunk to evaluate (JSON array)\n"
        + payload
        + "\n\n"
        + pool_markdown
    )


def make_evidence_selection_prompt(
    base_prompt: str,
    row: pd.Series,
    item_chunk: list[dict[str, Any]],
    pool_markdown: str,
) -> str:
    """Step A: evidence selection only (JSON array)."""
    payload = json.dumps(item_chunk, ensure_ascii=False, indent=2)
    return (
        base_prompt
        + "\n\n## Output format hard constraints (Step A only)\n"
        + "- Return ONLY one valid JSON array; no markdown fences, no commentary.\n"
        + "- Do NOT output Disclosure, Page, Context, Value, or ReportUnit in this step.\n"
        + "\n## Step A — evidence selection\n"
        + "For each item in the chunk, return one JSON object with:\n"
        + '- Code (string, must match the item)\n'
        + '- selected_candidate_ids: 1–3 strings like \"C1\", \"C3\" from the pool below\n'
        + '- supported_qualifiers: short strings (e.g. boundary, method, baseline, assurance) supported by those candidates\n'
        + '- missing_qualifiers: short strings implied by the Metric but not found in the candidates\n'
        + '- evidence_directness: one of direct | partial | weak\n'
        + '- notes: brief rationale (any language)\n'
        + "\n\n## Company Metadata\n"
        + f"- company_id: {_clean(row.get('company_id'))}\n- company_name: {_clean(row.get('company_name'))}\n"
        + f"- report_year: {_clean(row.get('report_year'))}\n"
        + "\n## Item chunk (JSON array)\n"
        + payload
        + "\n\n"
        + pool_markdown
    )


def make_final_classification_prompt(
    base_prompt: str,
    row: pd.Series,
    item_chunk: list[dict[str, Any]],
    pool_markdown: str,
    evidence_step_json: str,
) -> str:
    """Step B: full rows given Step A JSON."""
    payload = json.dumps(item_chunk, ensure_ascii=False, indent=2)
    return (
        base_prompt
        + "\n\n## Output format hard constraints (Step B — final)\n"
        + "- Return ONLY one valid JSON array; no markdown fences, no commentary.\n"
        + '- Page must be a JSON array; Context must align with Page.\n'
        + "- Respect Step A: use evidence from selected_candidate_ids; if evidence_directness is weak, "
        + "do not label higher than partially_disclosed unless the Metric is clearly fully met.\n"
        + "\n## Step A result (evidence selection JSON — follow this)\n"
        + evidence_step_json
        + "\n\n## Company Metadata\n"
        + f"- company_id: {_clean(row.get('company_id'))}\n- company_name: {_clean(row.get('company_name'))}\n"
        + f"- report_year: {_clean(row.get('report_year'))}\n"
        + "\n## Item chunk (JSON array)\n"
        + payload
        + "\n\n"
        + pool_markdown
    )


def needs_refine_second_retrieval(row: dict[str, Any], template_item: dict[str, Any]) -> bool:
    """Narrow-query second retrieval for borderline / high-risk rows."""
    d = _clean(row.get("Disclosure")).lower()
    if d not in ("high_quality_disclosed", "disclosed", "partially_disclosed"):
        return False
    if item_blob_high_risk_precheck(template_item):
        return True
    ctx = _to_list(row.get("Context"))
    if len(ctx) <= 1:
        one = _clean(ctx[0]) if ctx else ""
        if len(one) < 140:
            return True
    try:
        conf = int(float(str(row.get("Confidence", 0))))
    except Exception:
        conf = 0
    if d in ("high_quality_disclosed", "disclosed") and conf < 48:
        return True
    return False


def make_reviewer_prompt(row: pd.Series, item_row: dict[str, Any]) -> str:
    metric = json.dumps(item_row, ensure_ascii=False, indent=2)
    page = json.dumps(item_row.get("Page"), ensure_ascii=False)
    ctx = json.dumps(item_row.get("Context"), ensure_ascii=False)
    disc = _clean(item_row.get("Disclosure"))
    return (
        "You are a strict disclosure reviewer. Answer with ONE JSON object only, no markdown.\n"
        "Question: Is the cited evidence DIRECT enough for this exact metric (not merely the same broad topic)?\n"
        f"Current Disclosure label: {disc}\n"
        f"Company year: {_clean(row.get('report_year'))}\n"
        "## Metric row\n"
        f"{metric}\n"
        "## Cited Page\n"
        f"{page}\n"
        "## Cited Context (verbatim excerpts)\n"
        f"{ctx}\n"
        'Return JSON keys: Code (string), max_disclosure_tier (one of: high_quality_disclosed, disclosed, '
        "partially_disclosed, not_disclosed), reason (short).\n"
        "If evidence is indirect, thematic, or could apply to many metrics, cap at partially_disclosed or not_disclosed.\n"
    )


def merge_chunk_results(chunk: list[dict[str, Any]], arr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep input row schema/columns, overlay model outputs with duplicate-Code-safe matching."""
    merged = [dict(it) for it in chunk]
    def _norm_metric_text(v: Any) -> str:
        s = _clean(v)
        if not s:
            return ""
        s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
        s = re.sub(r"\s+", " ", s).strip().lower()
        return s
    def _as_list(v: Any) -> list[Any]:
        if isinstance(v, list):
            return v
        if v is None:
            return []
        s = str(v).strip()
        if not s:
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                obj = json.loads(s)
                return obj if isinstance(obj, list) else []
            except Exception:
                return []
        return [s]

    def _normalize_row(base: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        out = dict(base)
        out.update(row)
        disclosure = _clean(out.get("Disclosure")).lower()
        if disclosure not in DISCLOSURE_LEVELS:
            disclosure = "not_disclosed"
            out["evaluation_status"] = "parse_failed"
            note = _clean(out.get("ParseNote"))
            extra = "normalized: invalid/empty Disclosure forced to not_disclosed."
            out["ParseNote"] = f"{note} {extra}".strip()
        out["Disclosure"] = disclosure
        out["Page"] = _as_list(out.get("Page"))
        out["Context"] = _as_list(out.get("Context"))
        if disclosure == "not_disclosed":
            out["EvidenceType"] = "none"
            out["Page"] = []
            out["Context"] = []
        elif not _clean(out.get("EvidenceType")):
            out["EvidenceType"] = "text"
        conf = _clean(out.get("Confidence"))
        if conf == "":
            out["Confidence"] = 0
        return out

    if not arr:
        return [_normalize_row(chunk[i], merged[i]) for i in range(len(merged))]
    key_to_indices: dict[tuple[str, str], list[int]] = {}
    code_to_indices: dict[str, list[int]] = {}
    for i, it in enumerate(chunk):
        c = _clean(it.get("Code"))
        m = _norm_metric_text(it.get("Metric"))
        if c:
            key_to_indices.setdefault((c, m), []).append(i)
            code_to_indices.setdefault(c, []).append(i)
    unmatched_idx: set[int] = set(range(len(chunk)))
    updated_idx: set[int] = set()
    code_matched = 0

    def _first_unmatched(indices: list[int]) -> int | None:
        for idx in indices:
            if idx in unmatched_idx:
                return idx
        return None

    def _pick_idx(obj: dict[str, Any]) -> int | None:
        c = _clean(obj.get("Code"))
        if not c:
            return None
        m = _norm_metric_text(obj.get("Metric"))
        # 1) strict: same Code + same Metric
        idx = _first_unmatched(key_to_indices.get((c, m), []))
        if idx is not None:
            return idx
        # 2) safe fallback: same Code only when there is exactly one unmatched candidate left
        candidates = [i for i in code_to_indices.get(c, []) if i in unmatched_idx]
        if len(candidates) == 1:
            return candidates[0]
        return None

    for obj in arr:
        if not isinstance(obj, dict):
            continue
        idx = _pick_idx(obj)
        if idx is not None:
            merged[idx].update(obj)
            unmatched_idx.discard(idx)
            updated_idx.add(idx)
            code_matched += 1
        # IMPORTANT: do NOT fill "next unmatched slot" because it causes cross-code misalignment.
    # Only fallback to index if NO rows matched by key/code at all.
    if code_matched == 0 and len(arr) == len(chunk):
        for i, obj in enumerate(arr):
            if isinstance(obj, dict):
                merged[i].update(obj)
                unmatched_idx.discard(i)
                updated_idx.add(i)

    out = [_normalize_row(chunk[i], merged[i]) for i in range(len(merged))]
    # Mark rows that were not matched by any model output when arr length mismatches.
    for i in range(len(out)):
        if i in updated_idx:
            continue
        # Keep frozen columns but explicitly mark as parse_failed for review/QC visibility.
        out[i]["evaluation_status"] = "parse_failed"
        prev = _clean(out[i].get("ParseNote"))
        msg = "LLM did not return a matched row for this Code+Metric; conservative default retained."
        out[i]["ParseNote"] = f"{prev} {msg}".strip()
    return out


def _best_of_duplicates(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pick best row per Code without reordering (ranking only)."""
    best: dict[str, dict[str, Any]] = {}
    best_rank: dict[str, tuple[int, int, int, int]] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        code = _clean(r.get("Code"))
        if not code:
            continue
        rk = _row_rank_for_dedup(r)
        prev = best_rank.get(code)
        if prev is None or rk > prev:
            best[code] = r
            best_rank[code] = rk
    return best


def materialize_final_rows_in_template_order(
    *,
    template_items: list[dict[str, Any]],
    produced_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return final rows with same count/order as template_items."""
    stats = {"template_rows": len(template_items), "produced_rows": len(produced_rows), "duplicate_codes_seen": 0, "missing_codes_filled": 0}
    seen_codes: set[str] = set()
    dup_codes: set[str] = set()
    for r in produced_rows:
        c = _clean(r.get("Code"))
        if not c:
            continue
        if c in seen_codes:
            dup_codes.add(c)
        else:
            seen_codes.add(c)
    stats["duplicate_codes_seen"] = len(dup_codes)
    def _norm_metric_text(v: Any) -> str:
        s = _clean(v)
        if not s:
            return ""
        s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
        s = re.sub(r"\s+", " ", s).strip().lower()
        return s

    def _strict_key(r: dict[str, Any]) -> tuple[str, str, str, str, str]:
        return (
            _clean(r.get("Code")).lower(),
            _norm_metric_text(r.get("Metric")),
            _clean(r.get("Topic")).lower(),
            _clean(r.get("Type")).lower(),
            _clean(r.get("Framework")).lower(),
        )

    def _code_metric_key(r: dict[str, Any]) -> tuple[str, str]:
        return (_clean(r.get("Code")).lower(), _norm_metric_text(r.get("Metric")))

    strict_map: dict[tuple[str, str, str, str, str], list[int]] = {}
    cm_map: dict[tuple[str, str], list[int]] = {}
    code_map: dict[str, list[int]] = {}
    for i, r in enumerate(produced_rows):
        strict_map.setdefault(_strict_key(r), []).append(i)
        cm_map.setdefault(_code_metric_key(r), []).append(i)
        c = _clean(r.get("Code")).lower()
        if c:
            code_map.setdefault(c, []).append(i)

    used_idx: set[int] = set()

    def _pick_best(indices: list[int]) -> int | None:
        cands = [i for i in indices if i not in used_idx]
        if not cands:
            return None
        # Prefer better-quality row for same logical key.
        return max(cands, key=lambda i: _row_rank_for_dedup(produced_rows[i]))

    out: list[dict[str, Any]] = []
    for it in template_items:
        idx = _pick_best(strict_map.get(_strict_key(it), []))
        if idx is None:
            idx = _pick_best(cm_map.get(_code_metric_key(it), []))
        if idx is None:
            code = _clean(it.get("Code")).lower()
            # Safe fallback to code-only only when exactly one unused candidate remains.
            rem = [i for i in code_map.get(code, []) if i not in used_idx]
            if len(rem) == 1:
                idx = rem[0]
        if idx is not None:
            used_idx.add(idx)
            out.append(produced_rows[idx])
            continue
        stats["missing_codes_filled"] += 1
        out.append(placeholder_results_for_chunk([it], note="Missing model output for this Code+Metric; conservative defaults applied.")[0])
    return out, stats


def _majority_nonempty(values: list[str]) -> str:
    freq: dict[str, int] = {}
    for v in values:
        if not v:
            continue
        freq[v] = freq.get(v, 0) + 1
    if not freq:
        return ""
    # Deterministic tie-break: highest freq, then lexicographically.
    return sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _derive_frozen_metadata(
    template_items: list[dict[str, Any]],
    row_meta: pd.Series,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k in FROZEN_METADATA_FIELDS:
        vals = [_clean(it.get(k)) for it in template_items if isinstance(it, dict)]
        chosen = _majority_nonempty(vals)
        if not chosen:
            chosen = _clean(row_meta.get(k))
        if k == "report_type" and chosen:
            chosen = chosen.lower()
        out[k] = chosen
    return out


def _norm_alias_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").strip().lower())


def _pick_alias_value(src: dict[str, Any], canonical_key: str) -> Any:
    for raw_k, raw_v in src.items():
        mapped = OUTPUT_ALIAS_TO_CANONICAL.get(_norm_alias_key(str(raw_k)))
        if mapped == canonical_key and _clean(raw_v):
            return raw_v
    return ""


def normalize_rows_for_output(
    rows: list[dict[str, Any]],
    *,
    template_items: list[dict[str, Any]],
    row_meta: pd.Series,
) -> list[dict[str, Any]]:
    """
    Enforce stable CSV schema and freeze per-report metadata fields.
    This prevents model-emitted unexpected keys from polluting headers.
    """
    frozen = _derive_frozen_metadata(template_items, row_meta)
    out: list[dict[str, Any]] = []
    for src in rows:
        row = src if isinstance(src, dict) else {}
        norm = {k: row.get(k, "") for k in STANDARD_OUTPUT_COLUMNS}
        # Limited alias fallback for note/review-like fields only.
        for k in ALIAS_FALLBACK_TARGETS:
            if _clean(norm.get(k)) == "":
                v = _pick_alias_value(row, k)
                if _clean(v):
                    norm[k] = v
        for k, v in frozen.items():
            if v:
                norm[k] = v
        # Keep empty as default when not reviewed.
        if not _clean(norm.get("review_status")):
            norm["review_status"] = ""
        out.append(norm)
    return out


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = list(rows[0].keys())
    seen = set(fieldnames)
    for row in rows[1:]:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    def _cell(v: Any) -> Any:
        # Normalize list/dict cells for CSV: always JSON-stringify.
        if isinstance(v, (list, dict)):
            try:
                return json.dumps(v, ensure_ascii=False)
            except Exception:
                return str(v)
        return v

    with path.open("w", encoding="utf-8", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _cell(row.get(k, "")) for k in fieldnames})


def _to_list(v: Any) -> list[Any]:
    if isinstance(v, list):
        return v
    if v is None:
        return []
    s = str(v).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, list) else [s]
        except Exception:
            return [s]
    return [s]


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _looks_like_midword_cut(s: str) -> bool:
    t = (s or "").rstrip()
    if len(t) < 8:
        return False
    if t.endswith(("...", "…", ".", ",", ";", ":", ")", "]", "}", "!", "?", "\"", "'")):
        return False
    # Common symptom: ends with short lowercase fragment, e.g. "pro"
    return re.search(r"[a-z]{2,6}$", t) is not None


def _down_confidence(row: dict[str, Any], drop: int = 12) -> None:
    try:
        c0 = int(float(str(row.get("Confidence", 0) or 0)))
    except Exception:
        c0 = 0
    row["Confidence"] = max(0, c0 - max(1, int(drop)))


def _local_repair_context_span(
    page_text_norm: str,
    ctx: str,
    *,
    force_expand: bool = False,
) -> tuple[str | None, bool]:
    """
    Try local repair on same page (normalized-text space).
    Returns (repaired_span, credible_hit).
    credible_hit=True means we found strong evidence the span exists on page.
    `repaired_span` is whitespace-normalized text, not a raw verbatim substring.
    """
    c_norm = _norm_ws(ctx)
    if not c_norm or not page_text_norm:
        return None, False
    if c_norm in page_text_norm and not force_expand:
        return c_norm, True

    words = [w for w in c_norm.split(" ") if w]
    if not words:
        return None, False
    # Try robust anchors from longer to shorter.
    anchors: list[str] = []
    for n in (10, 8, 6, 5, 4):
        if len(words) >= n:
            anchors.append(" ".join(words[:n]))
    anchor_pos = -1
    anchor_used = ""
    for a in anchors:
        p = page_text_norm.find(a)
        if p >= 0:
            anchor_pos = p
            anchor_used = a
            break
    if anchor_pos < 0:
        return None, False

    # Extract a complete sentence-like chunk around anchor.
    left = page_text_norm.rfind(". ", 0, anchor_pos)
    left = max(left, page_text_norm.rfind("; ", 0, anchor_pos))
    left = max(left, page_text_norm.rfind(": ", 0, anchor_pos))
    start = 0 if left < 0 else left + 2

    probe_from = anchor_pos + len(anchor_used)
    right_candidates = [
        page_text_norm.find(". ", probe_from),
        page_text_norm.find("; ", probe_from),
        page_text_norm.find(": ", probe_from),
    ]
    right_candidates = [x for x in right_candidates if x >= 0]
    end = min(right_candidates) + 1 if right_candidates else min(len(page_text_norm), probe_from + 260)

    repaired = page_text_norm[start:end].strip()
    if len(repaired) < max(30, len(anchor_used)):
        return None, True
    return repaired, True


def apply_context_integrity_gate(
    rows: list[dict[str, Any]],
    *,
    report_rc: Any,
    final_pass: bool,
) -> tuple[list[dict[str, Any]], dict[str, int], list[int]]:
    """
    Validate each Context span against cited page text.
    If invalid (especially mid-word truncation), cap label to partially_disclosed.
    """
    page_text_map: dict[str, str] = {}
    for seg in list(getattr(report_rc.document_content, "segments", []) or []):
        pn = str(getattr(seg, "page_number", "")).strip()
        if not pn:
            continue
        txt = _norm_ws(str(getattr(seg, "content", "") or ""))
        if not txt:
            continue
        page_text_map[pn] = f"{page_text_map.get(pn, '')} {txt}".strip()

    stats = {
        "rows_checked": len(rows),
        "rows_with_invalid_context": 0,
        "locally_repaired_rows": 0,
        "invalid_spans_removed": 0,
        "midword_tail_hits": 0,
        "retry_candidates": 0,
        "downgraded_hq_to_disclosed": 0,
        "downgraded_to_partially": 0,
        "downgraded_to_not_disclosed": 0,
        "kept_partial_with_low_confidence": 0,
    }
    out: list[dict[str, Any]] = []
    retry_indices: list[int] = []
    for i, r in enumerate(rows):
        row = dict(r)
        pages = [str(x).strip() for x in _to_list(row.get("Page"))]
        ctxs = [str(x) for x in _to_list(row.get("Context"))]
        disclosure = _clean(row.get("Disclosure")).lower()
        invalid = False
        midword = False
        credible_exists = False
        repaired_any = False
        removed_spans = 0

        if pages and ctxs and len(pages) == len(ctxs):
            kept_pages: list[str] = []
            kept_ctxs: list[str] = []
            for j, (p, c) in enumerate(zip(pages, ctxs)):
                if not c.strip():
                    invalid = True
                    removed_spans += 1
                    continue
                page_text = page_text_map.get(p, "")
                c_norm = _norm_ws(c)
                if not c_norm:
                    invalid = True
                    removed_spans += 1
                    continue
                if _looks_like_midword_cut(c):
                    midword = True
                # Must be contiguous substring after whitespace normalization.
                if page_text and c_norm in page_text:
                    # Even when a substring exists on the page, a trailing
                    # mid-word fragment is not reviewer-friendly evidence and
                    # should be repaired or rejected.
                    if _looks_like_midword_cut(c):
                        midword = True
                        repaired, credible = _local_repair_context_span(
                            page_text,
                            c,
                            force_expand=True,
                        )
                        credible_exists = credible_exists or credible
                        if repaired:
                            kept_pages.append(p)
                            kept_ctxs.append(repaired)
                            repaired_any = True
                            continue
                        invalid = True
                        removed_spans += 1
                        continue
                    credible_exists = True
                    kept_pages.append(p)
                    kept_ctxs.append(c_norm)
                    continue
                repaired, credible = _local_repair_context_span(page_text, c)
                credible_exists = credible_exists or credible
                if repaired:
                    kept_pages.append(p)
                    kept_ctxs.append(repaired)
                    repaired_any = True
                    continue
                invalid = True
                removed_spans += 1
                if _looks_like_midword_cut(c):
                    midword = True
            if kept_pages and kept_ctxs:
                row["Page"] = kept_pages
                row["Context"] = kept_ctxs
            if repaired_any:
                stats["locally_repaired_rows"] += 1
            if removed_spans > 0:
                stats["invalid_spans_removed"] += removed_spans
        elif pages or ctxs:
            invalid = True
            removed_spans += max(len(pages), len(ctxs))
            stats["invalid_spans_removed"] += max(len(pages), len(ctxs))

        if invalid:
            stats["rows_with_invalid_context"] += 1
            if midword:
                stats["midword_tail_hits"] += 1
            note = _clean(row.get("ParseNote"))
            tail = "context_integrity: context is not a contiguous page substring."
            if midword:
                tail += " possible mid-word truncation detected."
            if not final_pass:
                # First pass: prefer rerun over immediate downgrade.
                row["ParseNote"] = f"{note} {tail} queued_for_single_item_rerun.".strip()
                retry_indices.append(i)
                stats["retry_candidates"] += 1
            else:
                # Final pass after rerun attempt: apply conservative staged fallback.
                if disclosure == "high_quality_disclosed":
                    if credible_exists:
                        row["Disclosure"] = "disclosed"
                        stats["downgraded_hq_to_disclosed"] += 1
                    else:
                        row["Disclosure"] = "partially_disclosed"
                        stats["downgraded_to_partially"] += 1
                elif disclosure == "disclosed":
                    row["Disclosure"] = "partially_disclosed"
                    stats["downgraded_to_partially"] += 1
                elif disclosure == "partially_disclosed":
                    # Keep partial, but mark lower reliability.
                    _down_confidence(row, drop=15)
                    stats["kept_partial_with_low_confidence"] += 1
                # If no surviving valid/repaired spans, clear evidence fields.
                if not _to_list(row.get("Page")) or not _to_list(row.get("Context")):
                    row["Page"] = []
                    row["Context"] = []
                    row["EvidenceType"] = "none"
                    if row.get("Disclosure") in ("high_quality_disclosed", "disclosed"):
                        row["Disclosure"] = "partially_disclosed"
                        stats["downgraded_to_partially"] += 1
                row["ParseNote"] = f"{note} {tail} final_pass_applied.".strip()
            row["evaluation_status"] = _clean(row.get("evaluation_status")) or "ok"
        out.append(row)
    return out, stats, retry_indices


def _risk_blob(row: dict[str, Any]) -> str:
    return " ".join(
        [
            _clean(row.get("Framework")),
            _clean(row.get("Topic")),
            _clean(row.get("Metric")),
            _clean(row.get("Code")),
            _clean(row.get("Category")),
        ]
    ).lower()


def _metric_type_for_rules(row: dict[str, Any]) -> str:
    """Use Category as primary quantitative/discussion type; fallback to Type for compatibility."""
    cat = _clean(row.get("Category")).lower()
    if cat:
        return cat
    return _clean(row.get("Type")).lower()


def _is_forced_review(row: dict[str, Any]) -> bool:
    disclosure = _clean(row.get("Disclosure")).lower()
    metric_type = _metric_type_for_rules(row)
    value = _clean(row.get("Value"))
    context = _to_list(row.get("Context"))
    page = _to_list(row.get("Page"))
    evidence_type = _clean(row.get("EvidenceType")).lower()
    # layer-3 trigger: quantitative high rating without value
    if metric_type == "quantitative" and not value and disclosure in ("high_quality_disclosed", "disclosed"):
        return True
    # layer-3 trigger: structural conflict
    if len(page) != len(context):
        return True
    if disclosure == "not_disclosed" and (context or page or evidence_type not in ("", "none")):
        return True
    # layer-3 trigger: weak evidence but high rating
    if disclosure in ("high_quality_disclosed", "disclosed") and len(context) <= 1 and evidence_type in ("", "none"):
        return True
    return False


def _high_risk_tier(row: dict[str, Any]) -> int:
    blob = _risk_blob(row)
    disclosure = _clean(row.get("Disclosure")).lower()
    if any(k in blob for k in HIGH_RISK_L1_TERMS):
        return 1
    if disclosure in ("high_quality_disclosed", "disclosed") and any(k in blob for k in HIGH_RISK_L2_FUZZY_TERMS):
        return 2
    if _is_forced_review(row):
        return 3
    return 0


def build_qc_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected_dist: dict[str, int] = {}
    conflicts: list[dict[str, Any]] = []
    anomalies: dict[str, int] = {
        "empty_context": 0,
        "page_context_count_mismatch": 0,
        "not_disclosed_has_evidence": 0,
        "quantitative_no_value_but_high_disclosure": 0,
        "invalid_disclosure_label": 0,
        "high_risk_items": 0,
    }
    review_queue: list[dict[str, Any]] = []
    empty_excerpt_rows = 0

    for i, r in enumerate(rows):
        expected = _clean(r.get("Expected")).lower() or "expected"
        disclosure = _clean(r.get("Disclosure")).lower() or "not_disclosed"
        evidence_type = _clean(r.get("EvidenceType")).lower()
        value = _clean(r.get("Value"))
        metric_type = _metric_type_for_rules(r)
        context = _to_list(r.get("Context"))
        page = _to_list(r.get("Page"))
        code = _clean(r.get("Code"))

        if expected == "expected":
            expected_dist[disclosure] = expected_dist.get(disclosure, 0) + 1

        if disclosure not in DISCLOSURE_LEVELS:
            anomalies["invalid_disclosure_label"] += 1
            conflicts.append({"row_index": i, "code": code, "issue": "invalid_disclosure_label", "disclosure": disclosure})

        if not context:
            anomalies["empty_context"] += 1
        if r.get("evaluation_status") == "parse_failed":
            empty_excerpt_rows += 1

        if len(page) != len(context):
            anomalies["page_context_count_mismatch"] += 1
            conflicts.append({"row_index": i, "code": code, "issue": "page_context_count_mismatch", "page_count": len(page), "context_count": len(context)})

        if disclosure == "not_disclosed" and (context or page or evidence_type not in ("", "none")):
            anomalies["not_disclosed_has_evidence"] += 1
            conflicts.append({"row_index": i, "code": code, "issue": "not_disclosed_has_evidence"})

        if metric_type == "quantitative" and not value and disclosure in ("high_quality_disclosed", "disclosed"):
            anomalies["quantitative_no_value_but_high_disclosure"] += 1
            conflicts.append({"row_index": i, "code": code, "issue": "quantitative_no_value_but_high_disclosure"})

        risk_tier = _high_risk_tier(r)
        if risk_tier > 0:
            anomalies["high_risk_items"] += 1
            if disclosure in ("high_quality_disclosed", "disclosed", "partially_disclosed") or risk_tier == 3:
                review_queue.append(
                    {
                        "row_index": i,
                        "code": code,
                        "framework": _clean(r.get("Framework")),
                        "topic": _clean(r.get("Topic")),
                        "metric": _clean(r.get("Metric")),
                        "disclosure": disclosure,
                        "risk_tier": risk_tier,
                    }
                )

    total = max(1, len(rows))
    return {
        "total_rows": len(rows),
        "expected_disclosure_distribution": expected_dist,
        "anomalies": anomalies,
        "empty_excerpt_rate": round(empty_excerpt_rows / total, 4),
        "rule_conflicts_count": len(conflicts),
        "rule_conflicts_preview": conflicts[:120],
        "high_risk_review_queue": review_queue[:500],
    }


def apply_conservative_gate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Conservative downgrade pass to reduce over-judgement."""
    stats = {
        "downgraded_high_to_disclosed": 0,
        "downgraded_to_partially": 0,
        "downgraded_to_not_disclosed": 0,
    }
    out: list[dict[str, Any]] = []
    for r in rows:
        row = dict(r)
        disclosure = _clean(row.get("Disclosure")).lower()
        evidence_type = _clean(row.get("EvidenceType")).lower()
        context = _to_list(row.get("Context"))
        page = _to_list(row.get("Page"))
        value = _clean(row.get("Value"))
        metric_type = _metric_type_for_rules(row)
        note = _clean(row.get("ParseNote"))

        # Hard block: not_disclosed cannot carry evidence fields
        if disclosure == "not_disclosed":
            row["EvidenceType"] = "none"
            row["Page"] = []
            row["Context"] = []
            out.append(row)
            continue

        # Weak evidence -> downgrade high_quality_disclosed to disclosed
        weak_evidence = (len(context) <= 1 and evidence_type in ("", "none")) or (len(page) != len(context))
        if disclosure == "high_quality_disclosed" and weak_evidence:
            row["Disclosure"] = "disclosed"
            stats["downgraded_high_to_disclosed"] += 1
            note2 = "conservative_gate: downgraded high_quality due to weak/structural evidence."
            row["ParseNote"] = f"{note} {note2}".strip()
            disclosure = "disclosed"

        # Quantitative without value should not stay high/disclosed
        if metric_type == "quantitative" and not value and disclosure in ("high_quality_disclosed", "disclosed"):
            row["Disclosure"] = "partially_disclosed"
            stats["downgraded_to_partially"] += 1
            note2 = "conservative_gate: quantitative without value downgraded."
            row["ParseNote"] = f"{_clean(row.get('ParseNote'))} {note2}".strip()
            disclosure = "partially_disclosed"

        # No usable evidence -> cap at not_disclosed
        if not context and disclosure in ("disclosed", "partially_disclosed"):
            row["Disclosure"] = "not_disclosed"
            row["EvidenceType"] = "none"
            row["Page"] = []
            row["Context"] = []
            stats["downgraded_to_not_disclosed"] += 1
            note2 = "conservative_gate: no usable evidence; downgraded to not_disclosed."
            row["ParseNote"] = f"{_clean(row.get('ParseNote'))} {note2}".strip()

        out.append(row)
    return out, stats


def strict_review_row(
    *,
    row_meta: pd.Series,
    item_row: dict[str, Any],
    base_prompt: str,
    report_rc: Any,
    non_hippo: EulerNonHippoRetriever,
    api_key: str,
    embed_url: str,
    embed_model: str,
    provider: str,
    chat_url: str,
    model: str,
    max_tokens: int,
    top_pages: int,
    evidence_pool_size: int = 8,
    snippet_chars: int = 1200,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """
    Strict review for one row.
    This function is also used by context-integrity rerun path:
    - re-retrieve evidence for a single item
    - re-run item-level extraction/classification with current prompt mode
    """
    try:
        ids = non_hippo.retrieve_segment_ids(
            [item_row],
            api_key=api_key,
            embed_url=embed_url,
            embed_model=embed_model,
            top_k=max(1, top_pages),
            pool_size=max(1, evidence_pool_size),
            semantic_top_n=max(top_pages * 3, evidence_pool_size),
            query_override=expanded_query_for_chunk([item_row]),
        )
        ids = diversify_segment_ids(report_rc, ids, max(1, evidence_pool_size))
        pool_md, _ = format_evidence_pool(
            report_rc,
            ids,
            max_candidates=max(1, evidence_pool_size),
            max_chars_per_snippet=snippet_chars,
        )
        if not pool_md.strip():
            return None, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        review_prompt = make_prompt_with_evidence_pool(base_prompt, row_meta, [item_row], pool_md)
        resp = call_llm_with_fallbacks(
            review_prompt,
            provider=provider,
            models=[model],
            api_key=api_key,
            chat_url=chat_url,
            max_tokens=max_tokens,
        )
        usage = pick_usage(resp)
        arr = extract_json_array(pick_content(resp))
        if not arr or not isinstance(arr[0], dict):
            return None, usage
        merged = dict(item_row)
        merged.update(arr[0])
        merged["review_status"] = "reviewed"
        return merged, usage
    except Exception:
        return None, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _retrieve_pool_ids(
    non_hippo: EulerNonHippoRetriever,
    report_rc: Any,
    chunk: list[dict[str, Any]],
    *,
    api_key: str,
    embed_url: str,
    embed_model: str,
    top_pages: int,
    pool_size: int,
    prefetch_narrow: bool,
) -> list[str]:
    base = non_hippo.retrieve_segment_ids(
        chunk,
        api_key=api_key,
        embed_url=embed_url,
        embed_model=embed_model,
        top_k=max(1, top_pages),
        pool_size=max(1, pool_size),
        semantic_top_n=max(pool_size * 2, top_pages),
        query_override=expanded_query_for_chunk(chunk),
    )
    if prefetch_narrow and chunk_has_high_risk_item(chunk):
        narrow = non_hippo.retrieve_segment_ids(
            chunk,
            api_key=api_key,
            embed_url=embed_url,
            embed_model=embed_model,
            top_k=max(1, top_pages),
            pool_size=max(1, pool_size),
            semantic_top_n=max(pool_size * 2, top_pages),
            query_override=narrow_query_for_chunk(chunk),
        )
        merged = merge_segment_ids_ordered(base, narrow, max(1, pool_size * 2))
    else:
        merged = base
    return diversify_segment_ids(report_rc, merged, max(1, pool_size))


def _llm_two_step_with_pool(
    *,
    base_prompt: str,
    row: pd.Series,
    chunk: list[dict[str, Any]],
    pool_md: str,
    provider: str,
    models: list[str],
    parse_retry_model: str,
    api_key: str,
    chat_url: str,
    max_tokens: int,
) -> tuple[list[dict[str, Any]] | None, dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    p_a = make_evidence_selection_prompt(base_prompt, row, chunk, pool_md)
    tok_a = min(2600, max(800, max_tokens))
    resp_a = call_llm_with_fallbacks(
        p_a, provider=provider, models=models, api_key=api_key, chat_url=chat_url, max_tokens=tok_a
    )
    u_a = pick_usage(resp_a)
    for k in usage:
        usage[k] += u_a.get(k, 0)
    raw_a = pick_content(resp_a)
    step_a = extract_json_array(raw_a)
    if not step_a:
        if parse_retry_model:
            resp_a2 = call_llm_once(
                p_a,
                provider=provider,
                model=parse_retry_model,
                api_key=api_key,
                chat_url=chat_url,
                max_tokens=tok_a,
            )
            u_a2 = pick_usage(resp_a2)
            for k in usage:
                usage[k] += u_a2.get(k, 0)
            step_a = extract_json_array(pick_content(resp_a2))
    evidence_json = json.dumps(step_a, ensure_ascii=False) if step_a else "[]"
    p_b = make_final_classification_prompt(base_prompt, row, chunk, pool_md, evidence_json)
    resp_b = call_llm_with_fallbacks(
        p_b, provider=provider, models=models, api_key=api_key, chat_url=chat_url, max_tokens=max_tokens
    )
    u_b = pick_usage(resp_b)
    for k in usage:
        usage[k] += u_b.get(k, 0)
    arr = extract_json_array(pick_content(resp_b))
    if not arr and parse_retry_model:
        resp_b2 = call_llm_once(
            p_b,
            provider=provider,
            model=parse_retry_model,
            api_key=api_key,
            chat_url=chat_url,
            max_tokens=max_tokens,
        )
        u_b2 = pick_usage(resp_b2)
        for k in usage:
            usage[k] += u_b2.get(k, 0)
        arr = extract_json_array(pick_content(resp_b2))
    return arr, usage


def _refine_chunk_rows_with_narrow_retrieval(
    *,
    base_ids: list[str],
    merged: list[dict[str, Any]],
    chunk: list[dict[str, Any]],
    row: pd.Series,
    base_prompt: str,
    report_rc: Any,
    non_hippo: EulerNonHippoRetriever,
    pool_size: int,
    snippet_chars: int,
    two_step: bool,
    provider: str,
    models: list[str],
    parse_retry_model: str,
    api_key: str,
    embed_url: str,
    embed_model: str,
    chat_url: str,
    top_pages: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    out = list(merged)
    for i, it in enumerate(chunk):
        if i >= len(out):
            break
        if not needs_refine_second_retrieval(out[i], it):
            continue
        extra = non_hippo.retrieve_segment_ids(
            [it],
            api_key=api_key,
            embed_url=embed_url,
            embed_model=embed_model,
            top_k=max(1, top_pages),
            pool_size=max(1, pool_size),
            semantic_top_n=max(pool_size * 2, top_pages),
            query_override=narrow_query_for_chunk([it]),
        )
        merged_ids = diversify_segment_ids(
            report_rc,
            merge_segment_ids_ordered(base_ids, extra, max(1, pool_size * 2)),
            max(1, pool_size),
        )
        pool_md, _ = format_evidence_pool(
            report_rc,
            merged_ids,
            max_candidates=max(1, pool_size),
            max_chars_per_snippet=snippet_chars,
        )
        if not pool_md.strip():
            continue
        one = [it]
        if two_step:
            arr2, u2 = _llm_two_step_with_pool(
                base_prompt=base_prompt,
                row=row,
                chunk=one,
                pool_md=pool_md,
                provider=provider,
                models=models,
                parse_retry_model=parse_retry_model,
                api_key=api_key,
                chat_url=chat_url,
                max_tokens=max_tokens,
            )
            for k in usage:
                usage[k] += u2.get(k, 0)
        else:
            prompt = make_prompt_with_evidence_pool(base_prompt, row, one, pool_md)
            resp = call_llm_with_fallbacks(
                prompt, provider=provider, models=models, api_key=api_key, chat_url=chat_url, max_tokens=max_tokens
            )
            u2 = pick_usage(resp)
            for k in usage:
                usage[k] += u2.get(k, 0)
            arr2 = extract_json_array(pick_content(resp))
        if arr2:
            m2 = merge_chunk_results(one, arr2)
            if m2:
                out[i] = m2[0]
    return out, usage


def apply_reviewer_gate(
    rows: list[dict[str, Any]],
    *,
    row_meta: pd.Series,
    provider: str,
    models: list[str],
    api_key: str,
    chat_url: str,
    reviewer_model: str,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    out: list[dict[str, Any]] = []
    rm = reviewer_model or models[0]
    for r in rows:
        row = dict(r)
        d = _clean(row.get("Disclosure")).lower()
        if d not in ("high_quality_disclosed", "disclosed", "partially_disclosed"):
            out.append(row)
            continue
        if not (d in ("high_quality_disclosed", "disclosed") or _high_risk_tier(row) > 0):
            out.append(row)
            continue
        try:
            prompt = make_reviewer_prompt(row_meta, row)
            resp = call_llm_with_fallbacks(
                prompt,
                provider=provider,
                models=[rm],
                api_key=api_key,
                chat_url=chat_url,
                max_tokens=min(800, max_tokens),
            )
            u = pick_usage(resp)
            for k in usage:
                usage[k] += u.get(k, 0)
            raw = pick_content(resp).strip()
            obj = None
            try:
                obj = json.loads(raw)
            except Exception:
                m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
                if m:
                    try:
                        obj = json.loads(m.group(0))
                    except Exception:
                        obj = None
            if isinstance(obj, dict):
                mt = _clean(obj.get("max_disclosure_tier"))
                if mt:
                    row = cap_disclosure_to_tier(row, mt)
                    prev = _clean(row.get("ParseNote"))
                    reason = _clean(obj.get("reason"))
                    if reason:
                        row["ParseNote"] = f"{prev} reviewer: {reason}".strip()
        except Exception:
            pass
        out.append(row)
    return out, usage


def _is_parse_failed(r: dict[str, Any]) -> bool:
    return str(r.get("evaluation_status", "")).strip().lower() == "parse_failed"


def parse_single_template_item(
    one: dict[str, Any],
    *,
    row: pd.Series,
    base_prompt: str,
    report_rc: Any,
    non_hippo: EulerNonHippoRetriever,
    provider: str,
    models: list[str],
    parse_retry_model: str,
    api_key: str,
    embed_url: str,
    embed_model: str,
    chat_url: str,
    top_pages_per_chunk: int,
    evidence_pool_size: int,
    snippet_chars: int,
    max_tokens: int,
    parse_retry_max_tokens: int,
    two_step: bool = True,
    dump_raw_llm: bool = False,
    raw_llm_dir: Path | None = None,
    company_id: str = "",
    file_name: str = "",
    item_idx: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Re-parse one template item (per-item retry path)."""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    pool_size = max(3, min(24, int(evidence_pool_size)))
    snip = max(400, int(snippet_chars))
    top_pages = dynamic_top_pages_for_chunk([one], max(1, top_pages_per_chunk))
    try:
        one_ids = _retrieve_pool_ids(
            non_hippo,
            report_rc,
            [one],
            api_key=api_key,
            embed_url=embed_url,
            embed_model=embed_model,
            top_pages=top_pages,
            pool_size=pool_size,
            prefetch_narrow=False,
        )
    except Exception:
        one_ids = []
    one_pool, _ = format_evidence_pool(
        report_rc,
        one_ids,
        max_candidates=pool_size,
        max_chars_per_snippet=snip,
    )
    if not one_pool.strip():
        return (
            placeholder_results_for_chunk(
                [one],
                note="No extractable text for per-item retry; defaults applied.",
            ),
            usage,
        )
    one_raw = ""
    one_arr: list[dict[str, Any]] | None = None
    try:
        if two_step:
            one_arr, u_one = _llm_two_step_with_pool(
                base_prompt=base_prompt,
                row=row,
                chunk=[one],
                pool_md=one_pool,
                provider=provider,
                models=models,
                parse_retry_model=parse_retry_model,
                api_key=api_key,
                chat_url=chat_url,
                max_tokens=max(max_tokens, parse_retry_max_tokens),
            )
            for k in usage:
                usage[k] += u_one.get(k, 0)
        else:
            one_prompt = make_prompt_with_evidence_pool(base_prompt, row, [one], one_pool)
            one_resp = call_llm_with_fallbacks(
                one_prompt,
                provider=provider,
                models=models,
                api_key=api_key,
                chat_url=chat_url,
                max_tokens=max(max_tokens, parse_retry_max_tokens),
            )
            u_one = pick_usage(one_resp)
            for k in usage:
                usage[k] += u_one.get(k, 0)
            one_raw = pick_content(one_resp)
            one_arr = extract_json_array(one_raw)
            if not one_arr and parse_retry_model:
                mt = max(max_tokens, parse_retry_max_tokens)
                one_arr, one_raw, one_resp, u_x = apply_parse_model_retry(
                    one_prompt,
                    resp=one_resp,
                    raw_text=one_raw,
                    arr=one_arr,
                    parse_retry_model=parse_retry_model,
                    provider=provider,
                    api_key=api_key,
                    chat_url=chat_url,
                    max_tokens=mt,
                )
                for k in usage:
                    usage[k] += u_x.get(k, 0)
        if one_arr:
            return merge_chunk_results([one], [one_arr[0]]), usage
        if dump_raw_llm and raw_llm_dir is not None:
            dump_raw_llm_text(
                raw_llm_dir,
                company_id=company_id,
                file_name=file_name,
                chunk_idx=item_idx,
                phase="retry_parse_failed_item",
                model_chain=models,
                text=one_raw,
            )
        return (
            placeholder_results_for_chunk(
                [one],
                note="LLM returned no valid JSON array after per-item retry; conservative defaults applied.",
            ),
            usage,
        )
    except Exception as e:
        return (
            placeholder_results_for_chunk([one], note=f"Request error after per-item retry: {e!s}"),
            usage,
        )


def _count_chunk_errors(items: list[dict[str, Any]], rows_by_code: dict[str, dict[str, Any]], chunk_size: int) -> int:
    err = 0
    for ch in chunked(items, max(1, chunk_size)):
        codes = [_clean(it.get("Code")) for it in ch]
        if any(_is_parse_failed(rows_by_code[c]) for c in codes if c and c in rows_by_code):
            err += 1
    return err


def apply_report_postprocessing(
    *,
    produced_rows: list[dict[str, Any]],
    template_items: list[dict[str, Any]],
    row: pd.Series,
    base_prompt: str,
    report_rc: Any,
    non_hippo: EulerNonHippoRetriever,
    args: argparse.Namespace,
    models: list[str],
    parse_retry_model: str,
    api_key: str,
    embed_url: str,
    chat_url: str,
    rerun_only_codes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    final_rows = [x for x in produced_rows if isinstance(x, dict)]

    if args.strict_review and final_rows:
        review_model = (args.review_model or models[0]).strip()
        review_candidates = [r for r in final_rows if _high_risk_tier(r) > 0]
        review_candidates = review_candidates[: max(0, args.review_max_items)]
        reviewed = 0
        for idx, item in enumerate(review_candidates, 1):
            newer, review_usage = strict_review_row(
                row_meta=row,
                item_row=item,
                base_prompt=base_prompt,
                report_rc=report_rc,
                non_hippo=non_hippo,
                api_key=api_key,
                embed_url=embed_url,
                embed_model=args.embed_model,
                provider=args.provider,
                chat_url=chat_url,
                model=review_model,
                max_tokens=args.max_tokens,
                top_pages=args.review_top_pages,
                evidence_pool_size=max(3, min(24, int(args.evidence_pool_size))),
                snippet_chars=max(400, int(args.snippet_chars)),
            )
            for k in usage:
                usage[k] += review_usage.get(k, 0)
            if newer is None:
                continue
            code = _clean(item.get("Code"))
            replaced_any = False
            for j in range(len(final_rows)):
                if code and _clean(final_rows[j].get("Code")) == code:
                    final_rows[j] = newer
                    replaced_any = True
            if replaced_any:
                reviewed += 1
            if idx % 20 == 0:
                print(f"  strict-review progress: {idx}/{len(review_candidates)}", flush=True)
        print(f"  strict-review done: reviewed={reviewed}/{len(review_candidates)}", flush=True)

    if final_rows:
        final_rows, ci_stats, retry_idx = apply_context_integrity_gate(
            final_rows,
            report_rc=report_rc,
            final_pass=False,
        )
        print(
            "  context-integrity pass1: "
            f"repaired={ci_stats['locally_repaired_rows']}, "
            f"invalid={ci_stats['rows_with_invalid_context']}, "
            f"removed_spans={ci_stats['invalid_spans_removed']}, "
            f"retry={ci_stats['retry_candidates']}, "
            f"midword={ci_stats['midword_tail_hits']}, "
            f"pending_downgrade_logic=deferred",
            flush=True,
        )
        if retry_idx and (not args.dry_run):
            target_codes: set[str] | None = None
            if rerun_only_codes is not None:
                target_codes = {_clean(c).lower() for c in rerun_only_codes if _clean(c)}
            selected_retry_idx: list[int] = []
            skipped_by_code = 0
            for ridx in retry_idx:
                if ridx < 0 or ridx >= len(final_rows):
                    continue
                if target_codes is not None:
                    code = _clean(final_rows[ridx].get("Code")).lower()
                    if not code or code not in target_codes:
                        skipped_by_code += 1
                        continue
                selected_retry_idx.append(ridx)
            max_retry = min(len(selected_retry_idx), max(1, args.review_max_items))
            done = 0
            for ridx in selected_retry_idx[:max_retry]:
                item = final_rows[ridx]
                newer, u_retry = strict_review_row(
                    row_meta=row,
                    item_row=item,
                    base_prompt=base_prompt,
                    report_rc=report_rc,
                    non_hippo=non_hippo,
                    api_key=api_key,
                    embed_url=embed_url,
                    embed_model=args.embed_model,
                    provider=args.provider,
                    chat_url=chat_url,
                    model=(args.review_model or models[0]).strip(),
                    max_tokens=max(args.max_tokens, args.parse_retry_max_tokens),
                    top_pages=max(args.review_top_pages, args.top_pages_per_chunk),
                    evidence_pool_size=max(3, min(24, int(args.evidence_pool_size))),
                    snippet_chars=max(400, int(args.snippet_chars)),
                )
                for k in usage:
                    usage[k] += u_retry.get(k, 0)
                if newer is not None:
                    final_rows[ridx] = newer
                    done += 1
            if target_codes is not None:
                print(
                    f"  context-integrity rerun: retried={max_retry}, replaced={done}, skipped_non_target={skipped_by_code}",
                    flush=True,
                )
            else:
                print(f"  context-integrity rerun: retried={max_retry}, replaced={done}", flush=True)
        final_rows, ci_stats2, _ = apply_context_integrity_gate(
            final_rows,
            report_rc=report_rc,
            final_pass=True,
        )
        print(
            "  context-integrity final: "
            f"invalid={ci_stats2['rows_with_invalid_context']}, "
            f"removed_spans={ci_stats2['invalid_spans_removed']}, "
            f"hq_to_disclosed={ci_stats2['downgraded_hq_to_disclosed']}, "
            f"to_partially={ci_stats2['downgraded_to_partially']}, "
            f"to_not_disclosed={ci_stats2['downgraded_to_not_disclosed']}, "
            f"partial_low_conf={ci_stats2['kept_partial_with_low_confidence']}",
            flush=True,
        )

    if args.reviewer_gate and final_rows:
        rev_model = (args.reviewer_model or models[0]).strip()
        final_rows, rev_u = apply_reviewer_gate(
            final_rows,
            row_meta=row,
            provider=args.provider,
            models=models,
            api_key=api_key,
            chat_url=chat_url,
            reviewer_model=rev_model,
            max_tokens=args.max_tokens,
        )
        for k in usage:
            usage[k] += rev_u.get(k, 0)
        print(f"  reviewer-gate done: tokens={rev_u['total_tokens']}", flush=True)

    if args.conservative_gate and final_rows:
        final_rows, gate_stats = apply_conservative_gate(final_rows)
        print(
            "  conservative-gate done: "
            f"high->disclosed={gate_stats['downgraded_high_to_disclosed']}, "
            f"to_partially={gate_stats['downgraded_to_partially']}, "
            f"to_not_disclosed={gate_stats['downgraded_to_not_disclosed']}",
            flush=True,
        )

    final_rows, mat_stats = materialize_final_rows_in_template_order(
        template_items=template_items,
        produced_rows=final_rows,
    )
    if mat_stats.get("duplicate_codes_seen", 0) > 0:
        print(f"  [WARN] duplicate codes seen in produced rows: {mat_stats['duplicate_codes_seen']}", flush=True)
    if mat_stats.get("missing_codes_filled", 0) > 0:
        print(f"  [WARN] missing codes filled with placeholders: {mat_stats['missing_codes_filled']}", flush=True)
    if len(final_rows) != len(template_items):
        raise RuntimeError(f"Row-count invariant violated: out={len(final_rows)} template={len(template_items)}")
    final_rows = normalize_rows_for_output(
        final_rows,
        template_items=template_items,
        row_meta=row,
    )
    return final_rows, usage


def manifest_index_by_key(manifest: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    out: dict[tuple[str, str], pd.Series] = {}
    for _, row in manifest.iterrows():
        out[(_clean(row.get("company_id")), _clean(row.get("file_name")))] = row
    return out


def row_series_from_checkpoint(ckpt: dict[str, Any]) -> pd.Series:
    results = ckpt.get("results") if isinstance(ckpt.get("results"), list) else []
    base = next((r for r in results if isinstance(r, dict)), {})
    return pd.Series(
        {
            "company_id": _clean(ckpt.get("company_id")) or _clean(base.get("company_id")),
            "file_name": _clean(ckpt.get("file_name")) or _clean(base.get("file_name")),
            "company_name": _clean(base.get("company_name")),
            "asx_code": _clean(base.get("asx_code")),
            "report_year": _clean(base.get("report_year")),
            "report_type": _clean(base.get("report_type")),
            "sasb_industry": _clean(base.get("sasb_industry")),
            "gri_sector": _clean(base.get("gri_sector")),
        }
    )


def retry_parse_failed_batch(
    *,
    args: argparse.Namespace,
    manifest: pd.DataFrame,
    base_prompt: str,
    data_dir: Path,
    items_dir: Path,
    out_csv_dir: Path,
    qc_out_dir: Path,
    raw_llm_dir: Path,
    checkpoint_dir: Path,
    non_hippo_emb_cache_dir: Path,
    embed_url: str,
    chat_url: str,
    models: list[str],
    parse_retry_model: str,
    api_key: str,
) -> None:
    manifest_idx = manifest_index_by_key(manifest)
    manifest_keys = set(manifest_idx.keys())
    ckpt_paths = sorted(checkpoint_dir.glob("*.checkpoint.json"))
    candidates: list[tuple[Path, int]] = []
    for p in ckpt_paths:
        ckpt = load_checkpoint(p)
        if not ckpt:
            continue
        cid = _clean(ckpt.get("company_id"))
        fname = _clean(ckpt.get("file_name"))
        if manifest_keys and (cid, fname) not in manifest_keys:
            continue
        results = ckpt.get("results") if isinstance(ckpt.get("results"), list) else []
        failed_n = sum(1 for r in results if isinstance(r, dict) and _is_parse_failed(r))
        if failed_n > 0:
            candidates.append((p, failed_n))
    if args.max_reports is not None:
        candidates = candidates[: args.max_reports]
    total = len(candidates)
    if total == 0:
        print("No checkpoints with evaluation_status=parse_failed found.", flush=True)
        return
    print(f"Retry parse_failed: {total} checkpoint(s) to process", flush=True)

    template_fallback = CFG_ITEMS_FALLBACK_DIRS if args.cli_items_dir is None else ()
    for i, (ckpt_path, failed_n) in enumerate(candidates, 1):
        ckpt = load_checkpoint(ckpt_path)
        assert ckpt is not None
        cid = _clean(ckpt.get("company_id"))
        fname = _clean(ckpt.get("file_name"))
        print(f"[{i}/{total}] retry {cid} {fname} (parse_failed rows={failed_n})", flush=True)
        row = manifest_idx.get((cid, fname))
        if row is None:
            row = row_series_from_checkpoint(ckpt)
        sasb = _clean(row.get("sasb_industry"))
        gri = _clean(row.get("gri_sector"))
        report_year = _clean(row.get("report_year"))

        by_csv = load_items_from_company_csv(items_dir, row, extra_dirs=template_fallback)
        if by_csv is not None:
            items, pool_meta = by_csv
        else:
            items, pool_meta = build_final_items(sasb, gri)
            pool_meta["items_source"] = "manifest_build"
        if args.max_items_per_report is not None:
            items = items[: args.max_items_per_report]
        total_chunks = len(chunked(items, max(1, args.chunk_size)))

        existing = [r for r in (ckpt.get("results") or []) if isinstance(r, dict)]
        failed_codes = {_clean(r.get("Code")) for r in existing if _is_parse_failed(r) and _clean(r.get("Code"))}
        items_to_retry = [it for it in items if _clean(it.get("Code")) in failed_codes]
        if not items_to_retry:
            print("  skip: no matching template rows for failed codes", flush=True)
            continue

        pdf_path = pdf_path_for_row(data_dir, report_year, fname)
        page_texts, text_status = load_pdf_page_texts(pdf_path, args.scan_pages)
        if text_status is not None:
            print(f"  skip pdf issue ({text_status}): {pdf_path}", flush=True)
            continue

        report_rc = pages_to_report_content(pdf_path, page_texts)
        non_hippo = EulerNonHippoRetriever(report_rc, cache_dir=non_hippo_emb_cache_dir)
        report_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        by_code: dict[str, dict[str, Any]] = {}
        for r in existing:
            c = _clean(r.get("Code"))
            if c:
                by_code[c] = r

        for j, one in enumerate(items_to_retry, 1):
            code = _clean(one.get("Code"))
            print(f"  retry item {j}/{len(items_to_retry)} code={code}", flush=True)
            parsed, u_item = parse_single_template_item(
                one,
                row=row,
                base_prompt=base_prompt,
                report_rc=report_rc,
                non_hippo=non_hippo,
                provider=args.provider,
                models=models,
                parse_retry_model=parse_retry_model,
                api_key=api_key,
                embed_url=embed_url,
                embed_model=args.embed_model,
                chat_url=chat_url,
                top_pages_per_chunk=args.top_pages_per_chunk,
                evidence_pool_size=args.evidence_pool_size,
                snippet_chars=args.snippet_chars,
                max_tokens=args.max_tokens,
                parse_retry_max_tokens=args.parse_retry_max_tokens,
                dump_raw_llm=args.dump_raw_llm,
                raw_llm_dir=raw_llm_dir,
                company_id=cid,
                file_name=fname,
                item_idx=j,
            )
            for k in report_usage:
                report_usage[k] += u_item.get(k, 0)
            if parsed and code:
                row_out = dict(parsed[0])
                if not _is_parse_failed(row_out):
                    row_out["evaluation_status"] = "ok"
                by_code[code] = row_out
            # Persist progress per-item so retry mode can resume without redoing completed items.
            interim_rows = list(by_code.values())
            interim_rows_by_code = {_clean(r.get("Code")): r for r in interim_rows if _clean(r.get("Code"))}
            interim_chunk_err = _count_chunk_errors(items, interim_rows_by_code, max(1, args.chunk_size))
            save_checkpoint(
                ckpt_path,
                {
                    "company_id": cid,
                    "file_name": fname,
                    "chunks_total": ckpt.get("chunks_total") or total_chunks,
                    "chunks_done": ckpt.get("chunks_done") or total_chunks,
                    "chunk_errors": interim_chunk_err,
                    "results": interim_rows,
                },
            )
            if j % 5 == 0 or j == len(items_to_retry):
                interim_failed = sum(1 for r in interim_rows if _is_parse_failed(r))
                print(
                    f"  checkpoint progress: retried={j}/{len(items_to_retry)}, remaining_parse_failed={interim_failed}",
                    flush=True,
                )
            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)

        merged_produced = list(by_code.values())
        final_rows, u_post = apply_report_postprocessing(
            produced_rows=merged_produced,
            template_items=items,
            row=row,
            base_prompt=base_prompt,
            report_rc=report_rc,
            non_hippo=non_hippo,
            args=args,
            models=models,
            parse_retry_model=parse_retry_model,
            api_key=api_key,
            embed_url=embed_url,
            chat_url=chat_url,
            rerun_only_codes=failed_codes,
        )
        for k in report_usage:
            report_usage[k] += u_post.get(k, 0)

        rows_by_code = {_clean(r.get("Code")): r for r in final_rows if _clean(r.get("Code"))}
        chunk_err = _count_chunk_errors(items, rows_by_code, max(1, args.chunk_size))
        out_csv_file = out_csv_dir / f"{Path(fname).stem}.csv"
        write_rows_csv(out_csv_file, final_rows)
        print(f"CSV written: {out_csv_file}", flush=True)
        print(
            "Token usage: "
            f"prompt={report_usage['prompt_tokens']}, "
            f"completion={report_usage['completion_tokens']}, "
            f"total={report_usage['total_tokens']}",
            flush=True,
        )

        still_failed = sum(1 for r in final_rows if _is_parse_failed(r))
        save_checkpoint(
            ckpt_path,
            {
                "company_id": cid,
                "file_name": fname,
                "chunks_total": ckpt.get("chunks_total") or len(chunked(items, max(1, args.chunk_size))),
                "chunks_done": ckpt.get("chunks_done") or len(chunked(items, max(1, args.chunk_size))),
                "chunk_errors": chunk_err,
                "results": final_rows,
            },
        )
        if still_failed:
            print(f"  checkpoint kept: {ckpt_path} (still has {still_failed} parse_failed rows)", flush=True)
        else:
            try:
                ckpt_path.unlink(missing_ok=True)
                print(f"  checkpoint removed: {ckpt_path}", flush=True)
            except Exception as e:
                print(f"[WARN] failed to remove checkpoint: {e}", flush=True)

        if args.qc_report:
            qc = build_qc_summary(final_rows)
            qc["company_id"] = cid
            qc["file_name"] = fname
            qc["sasb_industry"] = sasb
            qc["gri_sector"] = gri
            qc["items_source"] = pool_meta.get("items_source", "")
            qc_file = qc_out_dir / f"{Path(fname).stem}.qc_summary.json"
            qc_file.write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                f"QC written: {qc_file} | empty_excerpt_rate={qc.get('empty_excerpt_rate')} | conflicts={qc.get('rule_conflicts_count')}",
                flush=True,
            )
    print("Done. parse_failed retry complete.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Euler batch parser")
    ap.add_argument("-i", "--input", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--max-reports", type=int, default=None)
    ap.add_argument("--max-items-per-report", type=int, default=None)
    ap.add_argument(
        "--retry-parse-failed",
        action="store_true",
        help="Re-parse only rows with evaluation_status=parse_failed from existing checkpoints, then write CSV.",
    )
    ap.add_argument("--qc-report", action="store_true", help="Write per-report QC summary JSON.")
    ap.add_argument("--strict-review", action="store_true", help="Second-pass review for high-risk rows only.")
    ap.add_argument("--conservative-gate", action="store_true", help="Apply conservative downgrade rules before write.")
    ap.add_argument("--dump-raw-llm", action="store_true")
    ap.add_argument(
        "--reviewer-gate",
        action="store_true",
        help="Run a lightweight reviewer gate on disclosed/high-risk rows to reduce overrating.",
    )
    ap.add_argument(
        "--out",
        "--out-csv-dir",
        dest="cli_out_csv_dir",
        default=None,
        metavar="DIR",
        help="Directory for parsed CSV output (default: CFG_OUT_CSV_DIR). Checkpoints live under <parent>/_checkpoints_euler.",
    )
    ap.add_argument(
        "--items-dir",
        "--part1-dir",
        dest="cli_items_dir",
        default=None,
        metavar="DIR",
        help="Primary template CSV dir (default: data/part1; also tries data/part2 unless overridden).",
    )
    args = ap.parse_args()

    load_env_if_present(Path(__file__).resolve().parent / ".env")
    # Fixed config (non-CLI)
    args.prompt = str(DEFAULT_PROMPT)
    args.out_csv_dir = (
        str(Path(args.cli_out_csv_dir).expanduser())
        if args.cli_out_csv_dir is not None
        else str(CFG_OUT_CSV_DIR)
    )
    args.data_dir = str(CFG_DATA_DIR)
    args.items_dir = (
        str(Path(args.cli_items_dir).expanduser())
        if args.cli_items_dir is not None
        else str(CFG_ITEMS_DIR)
    )
    args.provider = CFG_PROVIDER
    args.model = CFG_MODEL
    args.base_url = CFG_BASE_URL
    args.api_key_env = CFG_API_KEY_ENV
    args.chunk_size = CFG_CHUNK_SIZE
    args.max_chars = CFG_MAX_CHARS
    args.scan_pages = CFG_SCAN_PAGES
    args.embed_model = CFG_EMBED_MODEL
    args.embed_base_url = CFG_EMBED_BASE_URL
    args.top_pages_per_chunk = CFG_TOP_PAGES_PER_CHUNK
    args.max_tokens = CFG_MAX_TOKENS
    args.sleep_sec = CFG_SLEEP_SEC
    args.dry_run = False
    args.review_model = CFG_REVIEW_MODEL
    args.review_top_pages = CFG_REVIEW_TOP_PAGES
    args.review_max_items = CFG_REVIEW_MAX_ITEMS
    args.qc_out_dir = str(CFG_QC_OUT_DIR)
    args.raw_llm_dir = str(CFG_RAW_LLM_DIR)
    args.parse_retry_max_tokens = CFG_PARSE_RETRY_MAX_TOKENS
    args.parse_retry_model = CFG_PARSE_RETRY_MODEL
    args.evidence_pool_size = CFG_EVIDENCE_POOL_SIZE
    args.snippet_chars = CFG_SNIPPET_CHARS
    args.reviewer_model = CFG_REVIEWER_MODEL
    args.non_hippo_emb_cache_dir = str(CFG_NON_HIPPO_EMB_CACHE_DIR)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}")

    eb = (args.embed_base_url or "").strip() or (args.base_url or "").strip() or os.environ.get("OPENAI_BASE_URL", "").strip()
    base_embed = eb.rstrip("/") if eb else PROVIDER_DEFAULT_BASE.get(args.provider, PROVIDER_DEFAULT_BASE["openai"]).rstrip("/")
    embed_url = base_embed if base_embed.endswith("/embeddings") else base_embed + "/embeddings"
    chat_url = resolve_chat_url(args.provider, args.base_url)
    models = resolve_model_chain(args.model)
    parse_retry_model = (args.parse_retry_model or os.environ.get("OPENAI_PARSE_RETRY_MODEL") or "").strip()

    manifest = read_csv_robust(Path(args.input))
    if args.max_reports is not None:
        manifest = manifest.head(args.max_reports)

    base_prompt = Path(args.prompt).read_text(encoding="utf-8")
    data_dir = Path(args.data_dir)
    items_dir = Path(args.items_dir)
    out_csv_dir = Path(args.out_csv_dir)
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    qc_out_dir = Path(args.qc_out_dir)
    raw_llm_dir = Path(args.raw_llm_dir)
    non_hippo_emb_cache_dir = Path(args.non_hippo_emb_cache_dir)
    non_hippo_emb_cache_dir.mkdir(parents=True, exist_ok=True)
    if args.qc_report:
        qc_out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_csv_dir.parent / "_checkpoints_euler"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.retry_parse_failed:
        retry_parse_failed_batch(
            args=args,
            manifest=manifest,
            base_prompt=base_prompt,
            data_dir=data_dir,
            items_dir=items_dir,
            out_csv_dir=out_csv_dir,
            qc_out_dir=qc_out_dir,
            raw_llm_dir=raw_llm_dir,
            checkpoint_dir=checkpoint_dir,
            non_hippo_emb_cache_dir=non_hippo_emb_cache_dir,
            embed_url=embed_url,
            chat_url=chat_url,
            models=models,
            parse_retry_model=parse_retry_model,
            api_key=api_key,
        )
        return

    total = len(manifest)
    for i, (_, row) in enumerate(manifest.iterrows(), 1):
            cid = _clean(row.get("company_id"))
            fname = _clean(row.get("file_name"))
            sasb = _clean(row.get("sasb_industry"))
            gri = _clean(row.get("gri_sector"))
            report_year = _clean(row.get("report_year"))
            pdf_path = pdf_path_for_row(data_dir, report_year, fname)
            out_csv_file = out_csv_dir / f"{Path(fname).stem}.csv"
            if out_csv_file.exists():
                print(f"[{i}/{total}] skip existing csv: {out_csv_file}", flush=True)
                continue

            print(f"[{i}/{total}] {cid} {fname}", flush=True)
            template_fallback = (
                CFG_ITEMS_FALLBACK_DIRS
                if args.cli_items_dir is None
                else ()
            )
            by_csv = load_items_from_company_csv(
                items_dir, row, extra_dirs=template_fallback
            )
            if by_csv is not None:
                items, pool_meta = by_csv
                print(
                    f"  items: {pool_meta.get('items_source')} "
                    f"({pool_meta.get('total_items')} rows) "
                    f"<- {pool_meta.get('items_csv', '')}",
                    flush=True,
                )
            else:
                # Template dirs miss → same item pool logic as export_report_items_csv.
                items, pool_meta = build_final_items(sasb, gri)
                pool_meta["items_source"] = "manifest_build"
                searched = [str(items_dir), *[str(d) for d in template_fallback]]
                print(
                    f"  WARN: no template CSV under {searched}; "
                    f"manifest_build ({pool_meta.get('total_items')} rows) "
                    f"sasb={sasb!r} gri={gri!r}",
                    flush=True,
                )
            if args.max_items_per_report is not None:
                items = items[: args.max_items_per_report]

            page_texts, text_status = load_pdf_page_texts(pdf_path, args.scan_pages)
            if text_status is not None:
                if text_status == "missing_pdf":
                    print(f"skip missing pdf: {pdf_path}", flush=True)
                elif text_status == "pypdf_unavailable":
                    print("skip pypdf unavailable: install with `pip install pypdf`", flush=True)
                elif text_status == "pdf_open_failed":
                    print(f"skip failed to open pdf: {pdf_path}", flush=True)
                else:
                    print(f"skip no text: {fname}", flush=True)
                continue

            report_rc = pages_to_report_content(pdf_path, page_texts)
            non_hippo = EulerNonHippoRetriever(report_rc, cache_dir=non_hippo_emb_cache_dir)

            chunks = chunked(items, max(1, args.chunk_size))
            ckpt_path = checkpoint_file(checkpoint_dir, cid, fname)
            ckpt = load_checkpoint(ckpt_path)
            if ckpt and isinstance(ckpt.get("chunks_done", 0), int):
                start_chunk = max(0, int(ckpt.get("chunks_done", 0)))
                all_results = list(ckpt.get("results", [])) if isinstance(ckpt.get("results"), list) else []
                chunk_err = int(ckpt.get("chunk_errors", 0))
                print(f"  resume: chunks_done={start_chunk}/{len(chunks)}", flush=True)
            else:
                start_chunk = 0
                all_results = []
                chunk_err = 0
            report_prompt_tokens = 0
            report_completion_tokens = 0
            report_total_tokens = 0

            for ci in range(start_chunk, len(chunks)):
                chunk = chunks[ci]
                print(f"  chunk {ci+1}/{len(chunks)} start", flush=True)
                two_step = True
                prefetch_narrow = True
                refine_second = True
                pool_size = max(3, min(24, int(args.evidence_pool_size)))
                snippet_chars = max(400, int(args.snippet_chars))
                top_pages_chunk = dynamic_top_pages_for_chunk(chunk, max(1, args.top_pages_per_chunk))

                try:
                    ids = _retrieve_pool_ids(
                        non_hippo,
                        report_rc,
                        chunk,
                        api_key=api_key,
                        embed_url=embed_url,
                        embed_model=args.embed_model,
                        top_pages=top_pages_chunk,
                        pool_size=pool_size,
                        prefetch_narrow=prefetch_narrow,
                    )
                except Exception as e:
                    print(f"  chunk {ci+1}/{len(chunks)} non-hippo retrieval error: {e}", flush=True)
                    ids = []

                pool_md = ""
                excerpt_mode = "none"
                pool_md, _ = format_evidence_pool(
                    report_rc,
                    ids,
                    max_candidates=pool_size,
                    max_chars_per_snippet=snippet_chars,
                )
                if pool_md.strip():
                    excerpt_mode = "evidence_pool"
                    if two_step:
                        excerpt_mode += "+two_step"
                    if prefetch_narrow and chunk_has_high_risk_item(chunk):
                        excerpt_mode += "+prefetch_narrow"

                has_evidence = bool(pool_md.strip())
                if not has_evidence:
                    chunk_err += 1
                    all_results.extend(
                        placeholder_results_for_chunk(
                            chunk, note="No extractable text for this chunk excerpt; defaults applied."
                        )
                    )
                    save_checkpoint(
                        ckpt_path,
                        {
                            "company_id": cid,
                            "file_name": fname,
                            "chunks_total": len(chunks),
                            "chunks_done": ci + 1,
                            "chunk_errors": chunk_err,
                            "results": all_results,
                        },
                    )
                    print(f"  chunk {ci+1}/{len(chunks)} done (empty excerpt)", flush=True)
                    continue

                raw_text = ""
                try:
                    if args.dry_run:
                        arr = []
                    elif two_step:
                        arr, u_two = _llm_two_step_with_pool(
                            base_prompt=base_prompt,
                            row=row,
                            chunk=chunk,
                            pool_md=pool_md,
                            provider=args.provider,
                            models=models,
                            parse_retry_model=parse_retry_model,
                            api_key=api_key,
                            chat_url=chat_url,
                            max_tokens=args.max_tokens,
                        )
                        report_prompt_tokens += u_two["prompt_tokens"]
                        report_completion_tokens += u_two["completion_tokens"]
                        report_total_tokens += u_two["total_tokens"]
                    else:
                        prompt = make_prompt_with_evidence_pool(base_prompt, row, chunk, pool_md)
                        resp = call_llm_with_fallbacks(
                            prompt,
                            provider=args.provider,
                            models=models,
                            api_key=api_key,
                            chat_url=chat_url,
                            max_tokens=args.max_tokens,
                        )
                        usage = pick_usage(resp)
                        report_prompt_tokens += usage["prompt_tokens"]
                        report_completion_tokens += usage["completion_tokens"]
                        report_total_tokens += usage["total_tokens"]
                        raw_text = pick_content(resp)
                        arr = extract_json_array(raw_text)
                        if not arr and parse_retry_model:
                            arr, raw_text, resp, u_extra = apply_parse_model_retry(
                                prompt,
                                resp=resp,
                                raw_text=raw_text,
                                arr=arr,
                                parse_retry_model=parse_retry_model,
                                provider=args.provider,
                                api_key=api_key,
                                chat_url=chat_url,
                                max_tokens=args.max_tokens,
                            )
                            report_prompt_tokens += u_extra["prompt_tokens"]
                            report_completion_tokens += u_extra["completion_tokens"]
                            report_total_tokens += u_extra["total_tokens"]

                    if not arr:
                        retried = False
                        if (not args.dry_run) and len(chunk) > 1:
                            retried = True
                            print(f"  chunk {ci+1}/{len(chunks)} invalid JSON; retry per-item", flush=True)
                            for one in chunk:
                                try:
                                    one_ids = _retrieve_pool_ids(
                                        non_hippo,
                                        report_rc,
                                        [one],
                                        api_key=api_key,
                                        embed_url=embed_url,
                                        embed_model=args.embed_model,
                                        top_pages=dynamic_top_pages_for_chunk([one], max(1, args.top_pages_per_chunk)),
                                        pool_size=pool_size,
                                        prefetch_narrow=False,
                                    )
                                except Exception:
                                    one_ids = []
                                one_pool, _ = format_evidence_pool(
                                    report_rc,
                                    one_ids,
                                    max_candidates=pool_size,
                                    max_chars_per_snippet=snippet_chars,
                                )
                                if not one_pool.strip():
                                    chunk_err += 1
                                    all_results.extend(
                                        placeholder_results_for_chunk(
                                            [one],
                                            note="No extractable text for per-item retry; defaults applied.",
                                        )
                                    )
                                    continue
                                if two_step:
                                    one_arr, u_one = _llm_two_step_with_pool(
                                        base_prompt=base_prompt,
                                        row=row,
                                        chunk=[one],
                                        pool_md=one_pool,
                                        provider=args.provider,
                                        models=models,
                                        parse_retry_model=parse_retry_model,
                                        api_key=api_key,
                                        chat_url=chat_url,
                                        max_tokens=max(args.max_tokens, args.parse_retry_max_tokens),
                                    )
                                    report_prompt_tokens += u_one["prompt_tokens"]
                                    report_completion_tokens += u_one["completion_tokens"]
                                    report_total_tokens += u_one["total_tokens"]
                                    if one_arr:
                                        merged_one = merge_chunk_results([one], [one_arr[0]])
                                        all_results.extend(merged_one)
                                    else:
                                        chunk_err += 1
                                        all_results.extend(
                                            placeholder_results_for_chunk(
                                                [one],
                                                note="LLM returned no valid JSON array after per-item retry; conservative defaults applied.",
                                            )
                                        )
                                    continue
                                else:
                                    one_prompt = make_prompt_with_evidence_pool(
                                        base_prompt, row, [one], one_pool
                                    )
                                try:
                                    one_resp = call_llm_with_fallbacks(
                                        one_prompt,
                                        provider=args.provider,
                                        models=models,
                                        api_key=api_key,
                                        chat_url=chat_url,
                                        max_tokens=max(args.max_tokens, args.parse_retry_max_tokens),
                                    )
                                    u_one = pick_usage(one_resp)
                                    report_prompt_tokens += u_one["prompt_tokens"]
                                    report_completion_tokens += u_one["completion_tokens"]
                                    report_total_tokens += u_one["total_tokens"]
                                    one_raw = pick_content(one_resp)
                                    one_arr = extract_json_array(one_raw)
                                    if not one_arr and parse_retry_model:
                                        mt = max(args.max_tokens, args.parse_retry_max_tokens)
                                        one_arr, one_raw, one_resp, u_x = apply_parse_model_retry(
                                            one_prompt,
                                            resp=one_resp,
                                            raw_text=one_raw,
                                            arr=one_arr,
                                            parse_retry_model=parse_retry_model,
                                            provider=args.provider,
                                            api_key=api_key,
                                            chat_url=chat_url,
                                            max_tokens=mt,
                                        )
                                        report_prompt_tokens += u_x["prompt_tokens"]
                                        report_completion_tokens += u_x["completion_tokens"]
                                        report_total_tokens += u_x["total_tokens"]
                                    if one_arr:
                                        merged_one = merge_chunk_results([one], [one_arr[0]])
                                        all_results.extend(merged_one)
                                    else:
                                        chunk_err += 1
                                        if args.dump_raw_llm:
                                            dump_raw_llm_text(
                                                raw_llm_dir,
                                                company_id=cid,
                                                file_name=fname,
                                                chunk_idx=ci + 1,
                                                phase="per_item_retry_parse_failed",
                                                model_chain=models,
                                                text=one_raw,
                                            )
                                        all_results.extend(
                                            placeholder_results_for_chunk(
                                                [one],
                                                note="LLM returned no valid JSON array after per-item retry; conservative defaults applied.",
                                            )
                                        )
                                except Exception as e:
                                    chunk_err += 1
                                    all_results.extend(
                                        placeholder_results_for_chunk(
                                            [one], note=f"Request error after per-item retry: {e!s}"
                                        )
                                    )
                        if not retried:
                            chunk_err += 1
                            if (not args.dry_run) and args.dump_raw_llm:
                                dump_raw_llm_text(
                                    raw_llm_dir,
                                    company_id=cid,
                                    file_name=fname,
                                    chunk_idx=ci + 1,
                                    phase="main_parse_failed",
                                    model_chain=models,
                                    text=raw_text if not args.dry_run else "",
                                )
                            note = (
                                "dry_run: no API call; placeholders only."
                                if args.dry_run
                                else "LLM returned no valid JSON array for this chunk; conservative defaults applied."
                            )
                            all_results.extend(placeholder_results_for_chunk(chunk, note=note))
                    else:
                        merged = merge_chunk_results(chunk, arr)
                        if refine_second and (not args.dry_run):
                            merged, u_ref = _refine_chunk_rows_with_narrow_retrieval(
                                base_ids=ids,
                                merged=merged,
                                chunk=chunk,
                                row=row,
                                base_prompt=base_prompt,
                                report_rc=report_rc,
                                non_hippo=non_hippo,
                                pool_size=pool_size,
                                snippet_chars=snippet_chars,
                                two_step=two_step,
                                provider=args.provider,
                                models=models,
                                parse_retry_model=parse_retry_model,
                                api_key=api_key,
                                embed_url=embed_url,
                                embed_model=args.embed_model,
                                chat_url=chat_url,
                                top_pages=top_pages_chunk,
                                max_tokens=args.max_tokens,
                            )
                            report_prompt_tokens += u_ref["prompt_tokens"]
                            report_completion_tokens += u_ref["completion_tokens"]
                            report_total_tokens += u_ref["total_tokens"]
                        for obj in merged:
                            if isinstance(obj, dict) and "evaluation_status" not in obj:
                                obj["evaluation_status"] = "ok"
                        all_results.extend(merged)
                except Exception as e:
                    chunk_err += 1
                    all_results.extend(placeholder_results_for_chunk(chunk, note=f"Request error: {e!s}"))
                save_checkpoint(
                    ckpt_path,
                    {
                        "company_id": cid,
                        "file_name": fname,
                        "chunks_total": len(chunks),
                        "chunks_done": ci + 1,
                        "chunk_errors": chunk_err,
                        "results": all_results,
                    },
                )
                print(f"  chunk {ci+1}/{len(chunks)} done (mode={excerpt_mode})", flush=True)
                if args.sleep_sec > 0:
                    time.sleep(args.sleep_sec)

            final_rows = [x for x in all_results if isinstance(x, dict)]

            if args.strict_review and final_rows:
                review_model = (args.review_model or models[0]).strip()
                review_candidates = [r for r in final_rows if _high_risk_tier(r) > 0]
                review_candidates = review_candidates[: max(0, args.review_max_items)]
                reviewed = 0
                for idx, item in enumerate(review_candidates, 1):
                    newer, review_usage = strict_review_row(
                        row_meta=row,
                        item_row=item,
                        base_prompt=base_prompt,
                        report_rc=report_rc,
                        non_hippo=non_hippo,
                        api_key=api_key,
                        embed_url=embed_url,
                        embed_model=args.embed_model,
                        provider=args.provider,
                        chat_url=chat_url,
                        model=review_model,
                        max_tokens=args.max_tokens,
                        top_pages=args.review_top_pages,
                        evidence_pool_size=max(3, min(24, int(args.evidence_pool_size))),
                        snippet_chars=max(400, int(args.snippet_chars)),
                    )
                    report_prompt_tokens += review_usage["prompt_tokens"]
                    report_completion_tokens += review_usage["completion_tokens"]
                    report_total_tokens += review_usage["total_tokens"]
                    if newer is None:
                        continue
                    code = _clean(item.get("Code"))
                    replaced_any = False
                    for j in range(len(final_rows)):
                        if code and _clean(final_rows[j].get("Code")) == code:
                            final_rows[j] = newer
                            replaced_any = True
                    if replaced_any:
                        reviewed += 1
                    if idx % 20 == 0:
                        print(f"  strict-review progress: {idx}/{len(review_candidates)}", flush=True)
                print(f"  strict-review done: reviewed={reviewed}/{len(review_candidates)}", flush=True)

            if final_rows:
                final_rows, ci_stats, retry_idx = apply_context_integrity_gate(
                    final_rows,
                    report_rc=report_rc,
                    final_pass=False,
                )
                print(
                    "  context-integrity pass1: "
                    f"repaired={ci_stats['locally_repaired_rows']}, "
                    f"invalid={ci_stats['rows_with_invalid_context']}, "
                    f"removed_spans={ci_stats['invalid_spans_removed']}, "
                    f"retry={ci_stats['retry_candidates']}, "
                    f"midword={ci_stats['midword_tail_hits']}, "
                    f"pending_downgrade_logic=deferred",
                    flush=True,
                )
                if retry_idx and (not args.dry_run):
                    # Retry only a bounded number of rows to control cost.
                    max_retry = min(len(retry_idx), max(1, args.review_max_items))
                    done = 0
                    for ridx in retry_idx[:max_retry]:
                        if ridx < 0 or ridx >= len(final_rows):
                            continue
                        item = final_rows[ridx]
                        newer, u_retry = strict_review_row(
                            row_meta=row,
                            item_row=item,
                            base_prompt=base_prompt,
                            report_rc=report_rc,
                            non_hippo=non_hippo,
                            api_key=api_key,
                            embed_url=embed_url,
                            embed_model=args.embed_model,
                            provider=args.provider,
                            chat_url=chat_url,
                            model=(args.review_model or models[0]).strip(),
                            max_tokens=max(args.max_tokens, args.parse_retry_max_tokens),
                            top_pages=max(args.review_top_pages, args.top_pages_per_chunk),
                            evidence_pool_size=max(3, min(24, int(args.evidence_pool_size))),
                            snippet_chars=max(400, int(args.snippet_chars)),
                        )
                        report_prompt_tokens += u_retry["prompt_tokens"]
                        report_completion_tokens += u_retry["completion_tokens"]
                        report_total_tokens += u_retry["total_tokens"]
                        if newer is not None:
                            final_rows[ridx] = newer
                            done += 1
                    print(
                        f"  context-integrity rerun: retried={max_retry}, replaced={done}",
                        flush=True,
                    )
                final_rows, ci_stats2, _ = apply_context_integrity_gate(
                    final_rows,
                    report_rc=report_rc,
                    final_pass=True,
                )
                print(
                    "  context-integrity final: "
                    f"invalid={ci_stats2['rows_with_invalid_context']}, "
                    f"removed_spans={ci_stats2['invalid_spans_removed']}, "
                    f"hq_to_disclosed={ci_stats2['downgraded_hq_to_disclosed']}, "
                    f"to_partially={ci_stats2['downgraded_to_partially']}, "
                    f"to_not_disclosed={ci_stats2['downgraded_to_not_disclosed']}, "
                    f"partial_low_conf={ci_stats2['kept_partial_with_low_confidence']}",
                    flush=True,
                )

            if args.reviewer_gate and final_rows:
                rev_model = (args.reviewer_model or models[0]).strip()
                final_rows, rev_u = apply_reviewer_gate(
                    final_rows,
                    row_meta=row,
                    provider=args.provider,
                    models=models,
                    api_key=api_key,
                    chat_url=chat_url,
                    reviewer_model=rev_model,
                    max_tokens=args.max_tokens,
                )
                report_prompt_tokens += rev_u["prompt_tokens"]
                report_completion_tokens += rev_u["completion_tokens"]
                report_total_tokens += rev_u["total_tokens"]
                print(
                    f"  reviewer-gate done: tokens={rev_u['total_tokens']}",
                    flush=True,
                )

            if args.conservative_gate and final_rows:
                final_rows, gate_stats = apply_conservative_gate(final_rows)
                print(
                    "  conservative-gate done: "
                    f"high->disclosed={gate_stats['downgraded_high_to_disclosed']}, "
                    f"to_partially={gate_stats['downgraded_to_partially']}, "
                    f"to_not_disclosed={gate_stats['downgraded_to_not_disclosed']}",
                    flush=True,
                )

            # Final rows must match template order/count.
            final_rows, mat_stats = materialize_final_rows_in_template_order(
                template_items=items,
                produced_rows=final_rows,
            )
            if mat_stats.get("duplicate_codes_seen", 0) > 0:
                print(f"  [WARN] duplicate codes seen in produced rows: {mat_stats['duplicate_codes_seen']}", flush=True)
            if mat_stats.get("missing_codes_filled", 0) > 0:
                print(f"  [WARN] missing codes filled with placeholders: {mat_stats['missing_codes_filled']}", flush=True)
            if len(final_rows) != len(items):
                raise RuntimeError(f"Row-count invariant violated: out={len(final_rows)} template={len(items)}")

            final_rows = normalize_rows_for_output(
                final_rows,
                template_items=items,
                row_meta=row,
            )
            write_rows_csv(out_csv_file, final_rows)
            print(f"CSV written: {out_csv_file}", flush=True)
            print(
                "Token usage: "
                f"prompt={report_prompt_tokens}, "
                f"completion={report_completion_tokens}, "
                f"total={report_total_tokens}",
                flush=True,
            )

            if args.qc_report:
                qc = build_qc_summary(final_rows)
                qc["company_id"] = cid
                qc["file_name"] = fname
                qc["sasb_industry"] = sasb
                qc["gri_sector"] = gri
                qc["items_source"] = pool_meta.get("items_source", "")
                qc_file = qc_out_dir / f"{Path(fname).stem}.qc_summary.json"
                qc_file.write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(
                    f"QC written: {qc_file} | empty_excerpt_rate={qc.get('empty_excerpt_rate')} | conflicts={qc.get('rule_conflicts_count')}",
                    flush=True,
                )
            # Checkpoint retention policy:
            # - Keep checkpoint when there are parse_failed rows (for resume/debug).
            # - Delete checkpoint when all rows are successful.
            has_failed_rows = any(
                str(r.get("evaluation_status", "")).strip().lower() == "parse_failed"
                for r in final_rows
                if isinstance(r, dict)
            )
            if has_failed_rows:
                print(f"  checkpoint kept: {ckpt_path} (contains parse_failed rows)", flush=True)
            else:
                try:
                    ckpt_path.unlink(missing_ok=True)
                    print(f"  checkpoint removed: {ckpt_path}", flush=True)
                except Exception as e:
                    print(f"[WARN] failed to remove checkpoint: {e}", flush=True)
    print("Done. CSV export complete.", flush=True)


if __name__ == "__main__":
    main()
