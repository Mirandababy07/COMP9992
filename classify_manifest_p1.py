"""
Classify each manifest_p1 row: SASB + GRI sector (GRI_11..14 or none).
SASB: tier-1 GICS-wide pool from gics_to_sasb_pool.json; tier-2 full 77 SASB if low/missing
confidence or empty SASB. PDF text uses keyword-scored pages plus early pages. Output adds
classification_confidence and classification_rationale.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore

# Default API base.
PROVIDER_DEFAULT_BASE: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}

GRI_ALLOWED = frozenset({"GRI_11", "GRI_12", "GRI_13", "GRI_14", "none"})

DEFAULT_SASB_MANIFEST = Path("standards/SASB_metrics/manifest.json")
DEFAULT_GICS_SASB_POOL = Path("standards/gics_to_sasb_pool.json")

# Config
DEFAULT_INPUT_MANIFEST = Path("manifest_p1.csv")
DEFAULT_OUTPUT_CSV = Path("manifest_p1_classified.csv")
DEFAULT_DATA_DIR = Path("data")
DEFAULT_PROVIDER = "openai"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MAX_CHARS = 24000
DEFAULT_SCAN_MAX_PAGES = 100
DEFAULT_HEAD_PAGES = 5
DEFAULT_MAX_PAGES_IN_OUTPUT = 28
DEFAULT_SLEEP_SEC = 0.35
DEFAULT_ENABLE_FULL_SASB_FALLBACK = True

# Page scoring for classification text.
# Tier 1: TOC / index pages.
_PAGE_TOC_WEIGHTS: dict[str, float] = {
    "table of contents": 7.0,
    "contents": 2.5,
    "index": 2.0,
}
# Tier 2: business overview pages.
_PAGE_BUSINESS_WEIGHTS: dict[str, float] = {
    "business overview": 7.0,
    "operations overview": 6.5,
    "business summary": 7.0,
    "summary of business": 6.0,
    "overview of business": 6.0,
    "principal activities": 5.5,
    "what we do": 5.5,
    "our business": 5.5,
    "group overview": 5.5,
    "corporate profile": 5.0,
    "company overview": 5.0,
    "about the company": 4.5,
    "who we are": 4.5,
    "about us": 4.0,
    "at a glance": 4.5,
    "our strategy": 4.5,
    "business model": 4.5,
    "business review": 4.5,
    "review of operations": 4.0,
    "strategic report": 4.0,
    "products and services": 4.0,
    "customers and markets": 4.0,
}
# Tier 3: support pages.
_PAGE_OTHER_WEIGHTS: dict[str, float] = {
    "operating segments": 3.5,
    "business segments": 3.5,
    "segment reporting": 3.5,
    "segment performance": 3.5,
    "management discussion": 3.5,
    "portfolio": 3.0,
    "projects": 2.5,
    "assets": 1.8,
    "ceo review": 3.0,
    "ceo's review": 3.0,
    "performance overview": 3.0,
    "financial review": 3.0,
}
_PAGE_FOCUS_WEAK: dict[str, float] = {
    "segment": 0.8,
    "operations": 0.5,
    "subsidiaries": 0.6,
    "our operations": 0.8,
    "revenue by": 0.8,
    "by geography": 0.7,
    "by region": 0.7,
}
# Extra weight when manifest gics_industry_group is Materials or Energy (mining / oil & gas style pages).
_GICS_MINING_ENERGY = frozenset({"Materials", "Energy"})
_PAGE_MINING_ENERGY_WEIGHTS: dict[str, float] = {
    "operations": 2.5,
    "projects": 2.2,
    "sites": 2.2,
    "mines": 3.0,
    "production": 2.8,
    "reserves": 2.8,
    "exploration": 2.8,
    "processing": 2.2,
    "assets": 1.5,
}


def load_env_if_present(dotenv_path: str | Path = ".env") -> None:
    """
    Load .env without overriding existing environment variables.
    """
    p = Path(dotenv_path)
    if not p.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=str(p), override=False)
        return
    except Exception:
        pass
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except Exception:
        pass


def should_rotate_model(status_code: int, resp_text: str) -> bool:
    """True if the next model in the pool should be tried (quota / rate / transient)."""
    t = (resp_text or "").lower()
    if status_code in (408, 409, 425, 429, 500, 502, 503, 504):
        return True
    if status_code == 402:
        return True
    rotate_keys = [
        "insufficient_quota",
        "quota",
        "rate limit",
        "rate_limit",
        "throttl",
        "model_not_found",
        "unsupported model",
        "model is not available",
        "service unavailable",
        "balance",
        "insufficient",
    ]
    return any(k in t for k in rotate_keys)


def resolve_chat_url(provider: str, base_url_cli: str | None) -> str:
    """
    Full .../chat/completions URL.
    OPENAI_BASE_URL or --base-url may be https://dashscope.aliyuncs.com/compatible-mode/v1
    """
    base = (base_url_cli or os.environ.get("OPENAI_BASE_URL", "").strip()).rstrip("/")
    if base:
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"
    b = PROVIDER_DEFAULT_BASE.get(provider, PROVIDER_DEFAULT_BASE["openai"]).rstrip("/")
    return f"{b}/chat/completions"


def resolve_model_chain(cli_model: str | None) -> list[str]:
    """Primary OPENAI_MODEL (or --model), then OPENAI_FALLBACK_MODELS in order; dedup."""
    primary = (cli_model or "").strip() or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4.1-mini"
    raw_fb = os.environ.get("OPENAI_FALLBACK_MODELS", "")
    out: list[str] = [primary]
    for m in raw_fb.split(","):
        m = m.strip()
        if m and m not in out:
            out.append(m)
    return out


def _has_completed_sasb(s: Any) -> bool:
    return bool(_clean(s))


def load_resume_state(out_path: Path, n: int, resume: bool) -> list[Optional[tuple[str, str, str, str, str, str]]]:
    """
    Per-row completion:
    (sasb, gri, classification_confidence, classification_rationale, sasb_pool_tier_used, classification_pages)
    if sasb set.
    """
    if not resume or not out_path.exists():
        return [None] * n
    try:
        old = pd.read_csv(out_path, dtype=str, keep_default_na=False)
    except Exception:
        return [None] * n
    if "sasb_industry" not in old.columns:
        return [None] * n

    out: list[Optional[tuple[str, str, str, str, str, str]]] = [None] * n
    for i in range(min(len(old), n)):
        sasb = _clean(old.iloc[i].get("sasb_industry", ""))
        gri = _clean(old.iloc[i].get("gri_sector", "none"))
        conf = _clean(old.iloc[i].get("classification_confidence", ""))
        rationale = _clean(old.iloc[i].get("classification_rationale", ""))
        tier = _clean(old.iloc[i].get("sasb_pool_tier_used", ""))
        pages = _clean(old.iloc[i].get("classification_pages", ""))
        if _has_completed_sasb(sasb):
            g = gri if gri in GRI_ALLOWED else "none"
            out[i] = (sasb, g, conf, rationale, tier, pages)
    return out


def write_classified_snapshot(
    out_path: Path,
    df: pd.DataFrame,
    filled: list[Optional[tuple[str, str, str, str, str, str]]],
) -> None:
    """Write full manifest_p1_classified.csv: pending rows get empty sasb, gri none, empty extras."""
    rows: list[dict[str, Any]] = []
    for i in range(len(df)):
        r = df.iloc[i]
        base = {c: r[c] for c in df.columns}
        slot = filled[i]
        if slot is not None:
            base["sasb_industry"] = slot[0]
            base["gri_sector"] = slot[1]
            base["classification_confidence"] = slot[2]
            base["classification_rationale"] = slot[3]
            base["sasb_pool_tier_used"] = slot[4]
            base["classification_pages"] = slot[5]
        else:
            base["sasb_industry"] = ""
            base["gri_sector"] = "none"
            base["classification_confidence"] = ""
            base["classification_rationale"] = ""
            base["sasb_pool_tier_used"] = ""
            base["classification_pages"] = ""
        rows.append(base)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def _clean(v) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    return str(v).strip()


def _strip_fences(s: str) -> str:
    m = re.search(r"```json(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(.*?)```", s, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return s.strip()


def _safe_json_loads(s: str) -> Optional[dict[str, Any]]:
    if not s:
        return None
    raw = _strip_fences(s)
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else None
    except Exception:
        return None


def load_sasb_industries(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data.get("semi_industry_to_file") or {}
    return sorted(m.keys())


def load_gics_sasb_pool(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): list(v) for k, v in data.items() if isinstance(v, list)}


def sasb_candidates_for_gics(
    gics_industry_group: str,
    pool: dict[str, list[str]],
    all_sasb: list[str],
) -> list[str]:
    """GICS -> SASB candidate pool; unknown GICS falls back to full SASB list."""
    key = _clean(gics_industry_group)
    if key in pool:
        allowed = set(all_sasb)
        # Keep the JSON order as an implicit prior; dedup while preserving order.
        seen: set[str] = set()
        out: list[str] = []
        for x in pool[key]:
            xx = _clean(x)
            if not xx or xx not in allowed or xx in seen:
                continue
            out.append(xx)
            seen.add(xx)
        if out:
            return out
    return list(all_sasb)


def _page_focus_score(text: str, gics_industry_group: str = "") -> float:
    t = (text or "").lower()
    s = 0.0
    for phrase, w in _PAGE_TOC_WEIGHTS.items():
        if phrase in t:
            s += w
    for phrase, w in _PAGE_BUSINESS_WEIGHTS.items():
        if phrase in t:
            s += w
    for phrase, w in _PAGE_OTHER_WEIGHTS.items():
        if phrase in t:
            s += w
    for phrase, w in _PAGE_FOCUS_WEAK.items():
        if phrase in t:
            s += w
    if _clean(gics_industry_group) in _GICS_MINING_ENERGY:
        for phrase, w in _PAGE_MINING_ENERGY_WEIGHTS.items():
            if phrase in t:
                s += w
    return s


def pdf_path_for_row(data_dir: Path, report_year: str, file_name: str) -> Path:
    y = _clean(report_year)
    if y.isdigit():
        return data_dir / f"FY{y}" / _clean(file_name)
    return data_dir / "unknown" / _clean(file_name)


def extract_text_for_classification(
    pdf_path: Path,
    max_chars: int = 24000,
    scan_max_pages: int = 100,
    head_pages: int = 5,
    max_pages_in_output: int = 28,
    gics_industry_group: str = "",
) -> tuple[str, dict[str, Any]]:
    """
    Score the first scan_max_pages (default 100) per page: TOC first, then business/operations
    overview, principal activities, what we do, segments, portfolio/projects, etc. For GICS Materials
    or Energy, add mining/energy terms (reserves, exploration, production, ...).
    Always include the first head_pages (default 5) as a small anchor; the rest are keyword-ranked.
    """
    if PdfReader is None:
        return "", {"error": "pypdf_not_installed"}
    if not pdf_path.exists():
        return "", {"error": "file_missing"}
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as e:
        return "", {"error": f"pdf_read_failed:{type(e).__name__}"}

    n_pages = len(reader.pages)
    if n_pages <= 0:
        return "", {"error": "empty_pdf"}

    scan_n = min(n_pages, scan_max_pages)
    page_texts: list[str] = []
    for i in range(scan_n):
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception:
            t = ""
        page_texts.append(t)

    gics_h = _clean(gics_industry_group)
    scores = [_page_focus_score(t, gics_h) for t in page_texts]
    ranked = sorted(range(scan_n), key=lambda i: scores[i], reverse=True)
    hp = max(0, min(head_pages, n_pages))
    pick: set[int] = set(range(0, hp))
    # Dynamic selection sizes based on scan window:
    # - high_score_pages: smaller set gated by a minimum score threshold
    # - top_scored_pages: broader set to increase recall for business pages after long front matter
    high_score_pages = min(max(8, round(scan_n * 0.12)), 16)
    top_scored_pages = min(max(12, round(scan_n * 0.20)), 24)
    for i in ranked[:high_score_pages]:
        if scores[i] >= 1.5 or i < hp:
            pick.add(i)
    for i in ranked[:top_scored_pages]:
        pick.add(i)

    ordered = sorted(pick)
    if len(ordered) > max_pages_in_output:
        head = [i for i in ordered if i < hp]
        rest = [i for i in ordered if i >= hp]
        rest_sorted = sorted(rest, key=lambda i: scores[i], reverse=True)
        keep = head + rest_sorted[: max(0, max_pages_in_output - len(head))]
        ordered = sorted(set(keep))

    chunks: list[str] = []
    nonempty = 0
    total_len = 0
    for i in ordered:
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            nonempty += 1
        block = f"\n\n[PAGE {i + 1}/{n_pages}]\n{t}"
        if total_len + len(block) > max_chars:
            remain = max_chars - total_len
            if remain > 200:
                chunks.append(block[:remain])
            break
        chunks.append(block)
        total_len += len(block)

    full = "".join(chunks).strip()
    return full[:max_chars], {
        "n_pages": n_pages,
        "scan_max_pages": scan_n,
        "head_pages": hp,
        "gics_industry_group": gics_h,
        "pages_included_1based": [i + 1 for i in ordered],
        "nonempty_pages_included": nonempty,
        "selection": "keyword_scored_plus_head",
    }


def normalize_gri_sector(raw: str) -> str:
    s = _clean(raw).replace(" ", "_").upper()
    if not s:
        return "none"
    if s == "NONE":
        return "none"
    mapping = {
        "GRI11": "GRI_11",
        "GRI12": "GRI_12",
        "GRI13": "GRI_13",
        "GRI14": "GRI_14",
        "GRI_11": "GRI_11",
        "GRI_12": "GRI_12",
        "GRI_13": "GRI_13",
        "GRI_14": "GRI_14",
    }
    return mapping.get(s, s if s in GRI_ALLOWED else "none")


def build_sector_prompt(
    company_id: str,
    company_name: str,
    asx_code: str,
    gics_industry_group: str,
    report_year: str,
    report_type: str,
    sasb_list_json: str,
    text_sample: str,
    repair_hint: str = "",
    pool_tier: str = "gics",
) -> str:
    hint = f"\nCorrection needed: {repair_hint}\n" if repair_hint else ""
    tier_note = ""
    if pool_tier == "full":
        tier_note = """
## Classification pass (2 of 2)
Pass 1 used a GICS-based SASB pool only. Pass 2 uses the FULL SASB list because pass 1 was low-confidence, missing confidence, or had no valid SASB. Pick the best match from the full list below.
"""
    else:
        tier_note = """
## Classification pass (1 of 2)
Pass 1: choose only from the GICS-related SASB pool below. If you would be unsure, output classification_confidence \"low\" rather than guessing a poor fit.
"""
    return f"""You map listed companies to SASB industries and GRI sector standards.
{tier_note}
## Company
- company_id: {company_id}
- company_name: {company_name}
- asx_code: {asx_code}
- gics_industry_group (used only as a weak prior; rely primarily on the report excerpt to determine the final SASB choice): {gics_industry_group}
- report_year: {report_year}
- report_type: {report_type}
{hint}
## SASB candidate industries (JSON array — choose EXACTLY one verbatim string from THIS list only)
{sasb_list_json}

## Rules — SASB
1) Choose exactly ONE string from the SASB list for "sasb_industry". Copy it verbatim (same spelling and punctuation).

## Rules — GRI sector (strict: primary operations only, not side exposure)
Use evidence from the excerpt about what the company **primarily** does (core revenue / main operating segments). Do NOT assign a GRI sector because of minor, non-core, or purely financial exposure.

- GRI_11 only if **primary operations** are oil and gas (exploration, production, midstream, refining/marketing, or oil & gas services as core business).
- GRI_12 only if **primary operations** are coal mining or coal as the core business.
- GRI_13 only if **primary operations** are agriculture, aquaculture, or commercial fishing (core business).
- GRI_14 only if **primary operations** are mining / extractive minerals (core business).
- none if none of the above is the primary business (including diversified companies where no single sector above dominates, or when evidence is insufficient).

## Output fields
- classification_confidence: high | medium | low (for sasb+gri together)
- classification_rationale: <=3 short sentences citing what in the excerpt supports primary operations and SASB choice.

## Required JSON shape (valid JSON only, no markdown fences)
{{"sasb_industry":"<exact from SASB list>","gri_sector":"GRI_11|GRI_12|GRI_13|GRI_14|none","classification_confidence":"high|medium|low","classification_rationale":"..."}}

## Report text excerpt
{text_sample}
"""


def call_llm(
    prompt: str,
    *,
    provider: str,
    model: str,
    api_key: str,
    chat_url: str,
    temperature: float = 0.1,
    max_tokens: int = 600,
) -> dict[str, Any]:
    if provider not in PROVIDER_DEFAULT_BASE:
        raise ValueError(f"Unsupported provider: {provider}. Use: {list(PROVIDER_DEFAULT_BASE.keys())}")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(chat_url, headers=headers, json=data, timeout=120)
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
    models: list[str],
    provider: str,
    api_key: str,
    chat_url: str,
    temperature: float = 0.1,
    max_tokens: int = 900,
) -> dict[str, Any]:
    """Try models in order; rotate on quota / rate limit / transient errors."""
    last_exc: Exception | None = None
    for model in models:
        try:
            return call_llm(
                prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                chat_url=chat_url,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RuntimeError as e:
            last_exc = e
            msg = str(e)
            m = re.match(r"LLM_HTTP_(\d+):", msg)
            code = int(m.group(1)) if m else 0
            rest = msg.split(":", 2)[-1] if ":" in msg else msg
            if not should_rotate_model(code, rest):
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("call_llm_with_fallbacks: no models")


def pick_llm_text(resp: dict[str, Any]) -> str:
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return ""


def _normalize_confidence(raw: str) -> str:
    c = _clean(raw).lower()
    if c in ("high", "medium", "low"):
        return c
    return ""


def parse_llm_sector_json(content: str) -> tuple[str, str, str, str]:
    parsed = _safe_json_loads(content) or {}
    sasb = _clean(parsed.get("sasb_industry", ""))
    gri = normalize_gri_sector(_clean(parsed.get("gri_sector", "")))
    if gri not in GRI_ALLOWED:
        gri = "none"
    conf = _normalize_confidence(
        _clean(parsed.get("classification_confidence", parsed.get("confidence", "")))
    )
    rationale = _clean(parsed.get("classification_rationale", parsed.get("rationale", "")))
    return sasb, gri, conf, rationale


def classify_with_retry(
    *,
    build_prompt_fn,
    allowed_sasb: set[str],
    provider: str,
    models: list[str],
    api_key: str,
    chat_url: str,
    max_tokens: int = 900,
) -> tuple[str, str, str, str]:
    """
    First attempt; if sasb_industry is not in the closed list, retry once with repair hint.
    Each LLM call tries models in order until one succeeds (quota-aware rotation).
    """
    prompt1 = build_prompt_fn(repair_hint="")
    resp = call_llm_with_fallbacks(
        prompt1,
        models=models,
        provider=provider,
        api_key=api_key,
        chat_url=chat_url,
        max_tokens=max_tokens,
    )
    sasb, gri, conf, rationale = parse_llm_sector_json(pick_llm_text(resp))
    if sasb in allowed_sasb:
        return sasb, gri, conf, rationale

    bad = sasb
    prompt2 = build_prompt_fn(
        repair_hint=f'Previous output had invalid sasb_industry "{bad}". '
        f"Must copy exactly one string from the SASB JSON array (verbatim).",
    )
    resp2 = call_llm_with_fallbacks(
        prompt2,
        models=models,
        provider=provider,
        api_key=api_key,
        chat_url=chat_url,
        max_tokens=max_tokens,
    )
    sasb2, gri2, conf2, rationale2 = parse_llm_sector_json(pick_llm_text(resp2))
    if sasb2 in allowed_sasb:
        return sasb2, gri2, conf2, rationale2
    g = gri2 if gri2 in GRI_ALLOWED else "none"
    return "", g, conf2, rationale2


def needs_full_sasb_fallback(sasb: str, conf: str, small_pool: set[str], full_pool: set[str]) -> bool:
    """
    Second pass when: empty SASB, invalid for pool, confidence low, or confidence missing.
    Skip if GICS pool already equals full SASB list (no gain).
    """
    if small_pool == full_pool:
        return False
    if not _has_completed_sasb(sasb):
        return True
    if sasb not in small_pool:
        return True
    c = _normalize_confidence(conf)
    if c == "low":
        return True
    if c == "":
        return True
    return False


def classify_two_tier(
    *,
    build_prompt_gics,
    build_prompt_full,
    small_pool: set[str],
    full_pool: set[str],
    provider: str,
    models: list[str],
    api_key: str,
    chat_url: str,
    max_tokens: int = 900,
    enable_full_fallback: bool = True,
) -> tuple[str, str, str, str, str]:
    """
    Tier 1: GICS-wide SASB pool. Tier 2: full SASB list if low/missing confidence or empty/invalid SASB.
    """
    sasb, gri, conf, rationale = classify_with_retry(
        build_prompt_fn=build_prompt_gics,
        allowed_sasb=small_pool,
        provider=provider,
        models=models,
        api_key=api_key,
        chat_url=chat_url,
        max_tokens=max_tokens,
    )
    if not enable_full_fallback:
        return sasb, gri, conf, rationale, "gics"
    if not needs_full_sasb_fallback(sasb, conf, small_pool, full_pool):
        return sasb, gri, conf, rationale, "gics"

    print("    second pass: full SASB list (low/missing confidence or empty SASB)", flush=True)
    sasb2, gri2, conf2, rationale2 = classify_with_retry(
        build_prompt_fn=build_prompt_full,
        allowed_sasb=full_pool,
        provider=provider,
        models=models,
        api_key=api_key,
        chat_url=chat_url,
        max_tokens=max_tokens,
    )
    return sasb2, gri2, conf2, rationale2, "full"


def main() -> None:
    ap = argparse.ArgumentParser(description="Classify manifest_p1 rows (SASB + GRI sector) via LLM + PDF excerpt.")
    ap.add_argument("-i", "--input", default=str(DEFAULT_INPUT_MANIFEST), help="Input manifest CSV")
    ap.add_argument("-o","--output",default=None,help="Output CSV path. Default: <input_stem>_classified.csv")
    ap.add_argument("--max-rows", type=int, default=None, help="Process only first N rows (debug)")
    args = ap.parse_args()

    load_env_if_present(Path(__file__).resolve().parent / ".env")

    sasb_path = DEFAULT_SASB_MANIFEST
    all_industries = load_sasb_industries(sasb_path)
    gics_pool = load_gics_sasb_pool(DEFAULT_GICS_SASB_POOL)

    df = pd.read_csv(args.input)
    df.columns = [str(c).strip() for c in df.columns]
    if args.max_rows is not None:
        df = df.head(args.max_rows)

    year_col = "report_year" if "report_year" in df.columns else "year"

    api_key = os.environ.get(DEFAULT_API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {DEFAULT_API_KEY_ENV} (set in .env)")

    chat_url = resolve_chat_url(DEFAULT_PROVIDER, None)
    model_chain = resolve_model_chain(None)

    data_dir = DEFAULT_DATA_DIR
    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_classified.csv")
    resume = True
    total = len(df)
    filled: list[Optional[tuple[str, str, str, str, str, str]]] = load_resume_state(out_path, total, resume)

    done_initial = sum(1 for x in filled if x is not None)
    pending_idx = [i for i in range(total) if filled[i] is None]
    pending_n = len(pending_idx)
    if resume and done_initial:
        print(
            f"Resume: skip {done_initial} rows with sasb_industry; {pending_n} rows left to classify.",
            flush=True,
        )

    if pending_n == 0:
        print(
            "Nothing to classify: every row already has sasb_industry.",
            flush=True,
        )
        print(f"Done: {total} rows -> {out_path}", flush=True)
        return

    for k, i in enumerate(pending_idx):
        r = df.iloc[i]
        company_id = _clean(r.get("company_id"))
        asx_code = _clean(r.get("asx_code"))
        file_name = _clean(r.get("file_name"))
        report_year = _clean(r.get(year_col))

        print(
            f"[{k + 1}/{pending_n}] (manifest row {i + 1}/{total}) {company_id} {asx_code} {file_name}",
            flush=True,
        )

        gics_val = _clean(r.get("gics_industry_group"))
        pdf_path = pdf_path_for_row(data_dir, report_year, file_name)
        text_sample, _meta = extract_text_for_classification(
            pdf_path,
            max_chars=DEFAULT_MAX_CHARS,
            scan_max_pages=DEFAULT_SCAN_MAX_PAGES,
            head_pages=DEFAULT_HEAD_PAGES,
            max_pages_in_output=DEFAULT_MAX_PAGES_IN_OUTPUT,
            gics_industry_group=gics_val,
        )
        pages_list = _meta.get("pages_included_1based") if isinstance(_meta, dict) else None
        if isinstance(pages_list, list) and all(isinstance(x, int) for x in pages_list):
            pages_out = ",".join(str(x) for x in pages_list)
        else:
            pages_out = ""
        sasb_candidates = sasb_candidates_for_gics(gics_val, gics_pool, all_industries)
        allowed_sasb_row = set(sasb_candidates)
        sasb_list_json = json.dumps(sasb_candidates, ensure_ascii=False)
        full_pool = set(all_industries)
        sasb_list_json_full = json.dumps(all_industries, ensure_ascii=False)

        sasb_out = ""
        gri_out = "none"
        conf_out = ""
        rationale_out = ""
        tier_used = ""

        if not text_sample:
            filled[i] = (sasb_out, gri_out, conf_out, rationale_out, tier_used, pages_out)
            write_classified_snapshot(out_path, df, filled)
            print(f"    no PDF text; wrote partial -> {out_path}", flush=True)
            continue

        def build_prompt_gics(repair_hint: str = "") -> str:
            return build_sector_prompt(
                company_id=company_id,
                company_name=_clean(r.get("company_name")),
                asx_code=_clean(r.get("asx_code")),
                gics_industry_group=gics_val,
                report_year=report_year,
                report_type=_clean(r.get("report_type")),
                sasb_list_json=sasb_list_json,
                text_sample=text_sample,
                repair_hint=repair_hint,
                pool_tier="gics",
            )

        def build_prompt_full(repair_hint: str = "") -> str:
            return build_sector_prompt(
                company_id=company_id,
                company_name=_clean(r.get("company_name")),
                asx_code=_clean(r.get("asx_code")),
                gics_industry_group=gics_val,
                report_year=report_year,
                report_type=_clean(r.get("report_type")),
                sasb_list_json=sasb_list_json_full,
                text_sample=text_sample,
                repair_hint=repair_hint,
                pool_tier="full",
            )

        try:
            sasb_out, gri_out, conf_out, rationale_out, tier_used = classify_two_tier(
                build_prompt_gics=build_prompt_gics,
                build_prompt_full=build_prompt_full,
                small_pool=allowed_sasb_row,
                full_pool=full_pool,
                provider=DEFAULT_PROVIDER,
                # provider/model/base-url/api-key-env are resolved by defaults + .env
                models=model_chain,
                api_key=api_key,
                chat_url=chat_url,
                enable_full_fallback=DEFAULT_ENABLE_FULL_SASB_FALLBACK,
            )
        except Exception as e:
            print(f"    classification failed: {e}", flush=True)
            sasb_out = ""
            gri_out = "none"
            conf_out = ""
            rationale_out = ""
            tier_used = ""

        filled[i] = (sasb_out, gri_out, conf_out, rationale_out, tier_used, pages_out)
        write_classified_snapshot(out_path, df, filled)
        tail = f"sasb={sasb_out or '(empty)'} gri={gri_out} conf={conf_out or '-'} tier={tier_used or '-'}"
        print(f"    {tail}", flush=True)

        if DEFAULT_SLEEP_SEC > 0:
            time.sleep(DEFAULT_SLEEP_SEC)

    empty_sasb = sum(1 for x in filled if x is not None and not _has_completed_sasb(x[0]))
    if empty_sasb:
        print(
            f"Note: {empty_sasb} rows have empty sasb_industry (re-run will retry them).",
            flush=True,
        )
    print(f"Done: {total} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
