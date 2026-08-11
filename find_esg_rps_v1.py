import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Config
DEFAULT_INPUT_CSV = "listed_sampling_with_websites.csv"
DEFAULT_OUTPUT_CSV = "esg_rps_found.csv"
DEFAULT_START_INDEX = 0
DEFAULT_MAX_PAGES = 30
DEFAULT_MAX_DEPTH = 2
DEFAULT_TIMEOUT_SEC = 25
DEFAULT_SLEEP_SEC = 0.6
DEFAULT_AI_TOP_K = 25
DEFAULT_AI_MIN_CONFIDENCE = 0.65
DEFAULT_AI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-AU,en;q=0.9",
}

NAV_KEYWORDS = [
    "sustainability",
    "esg",
    "climate",
    "report",
    "reports",
    "investor",
    "investors",
    "investor centre",
    "investor center",
    "financial report",
    "financial reports",
    "shareholder",
    "governance",
]

SUSTAINABILITY_KEYS = [
    "sustainability report",
    "sustainability",
    "sustainability-related reporting",
    "esg report",
    "esg",
    "impact report",
    "corporate responsibility report",
    "responsibility report",
    "csr report",
    "non-financial report",
    "non financial report",
    "environmental social governance",
    "climate report",
    "tcfd",
    "net zero",
]
ANNUAL_KEYS = [
    "annual report",
    "annual reports",
    "integrated report",
    "financial report",
    "appendix 4e",
]
GOVERNANCE_KEYS = [
    "governance statement",
    "corporate governance",
    "appendix 4g",
    "modern slavery",
]
QUARTERLY_KEYS = [
    "quarterly",
    "interim",
    "half year",
    "half-year",
    "q1",
    "q2",
    "q3",
    "q4",
]


@dataclass(frozen=True)
class Candidate:
    url: str
    title: str
    source: str
    context: str = ""


def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def domain_of(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower()
    except Exception:
        return ""


def strip_www(domain: str) -> str:
    d = (domain or "").lower().strip()
    return d[4:] if d.startswith("www.") else d


def same_or_subdomain(url_or_domain: str, base_domain: str) -> bool:
    d = url_or_domain if "." in url_or_domain and "://" not in url_or_domain else domain_of(url_or_domain)
    d = strip_www(d)
    b = strip_www(base_domain)
    return bool(d and b and (d == b or d.endswith("." + b)))


def fetch_html(session: requests.Session, url: str, timeout: int = 25) -> Optional[str]:
    try:
        r = session.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        ctype = (r.headers.get("Content-Type", "") or "").lower()
        if r.status_code != 200:
            return None
        if "html" not in ctype and "<html" not in (r.text or "").lower():
            return None
        return r.text
    except Exception:
        return None


def extract_links(html: str, base_url: str) -> list[tuple[str, str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    out: list[tuple[str, str, str]] = []
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        if href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        abs_url = urljoin(base_url, href)
        text = normalize_space(a.get_text(" ", strip=True))
        parent_text = ""
        try:
            parent = a.parent
            if parent is not None:
                parent_text = normalize_space(parent.get_text(" ", strip=True))
        except Exception:
            parent_text = ""
        out.append((abs_url, text, parent_text))
    return out


def page_title_from_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    t = soup.find("title")
    if not t:
        return ""
    return normalize_space(t.get_text(" ", strip=True))


def candidate_text(c: Candidate) -> str:
    return f"{c.title} {c.url} {c.context}"


def truncate_text(s: str, max_len: int = 220) -> str:
    x = normalize_space(s)
    if len(x) <= max_len:
        return x
    return x[: max_len - 3] + "..."


def load_env_if_present(dotenv_path: str = ".env") -> None:
    """Load .env without overriding existing variables."""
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


def build_model_pool(
    cli_models: str,
    cli_model: str,
    env_models: str,
    env_fallback_models: str,
    env_model: str,
) -> list[str]:
    """
    Build ordered model pool with dedup:
    cli --ai-models > cli --ai-model > OPENAI_MODELS > OPENAI_FALLBACK_MODELS > OPENAI_MODEL.
    """
    raw: list[str] = []
    if cli_models:
        raw.extend([x.strip() for x in cli_models.split(",") if x.strip()])
    if cli_model:
        raw.append(cli_model.strip())
    if env_models:
        raw.extend([x.strip() for x in env_models.split(",") if x.strip()])
    if env_fallback_models:
        raw.extend([x.strip() for x in env_fallback_models.split(",") if x.strip()])
    if env_model:
        raw.append(env_model.strip())

    out: list[str] = []
    seen = set()
    for m in raw:
        if m and m not in seen:
            out.append(m)
            seen.add(m)
    return out


def should_rotate_model(status_code: int, resp_text: str) -> bool:
    t = (resp_text or "").lower()
    if status_code in (408, 409, 425, 429, 500, 502, 503, 504):
        return True
    # quota/limit/model unavailable style errors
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
    ]
    return any(k in t for k in rotate_keys)


def classify_report_type(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in QUARTERLY_KEYS):
        return "quarterly"
    if any(k in t for k in SUSTAINABILITY_KEYS):
        return "sustainability"
    if any(k in t for k in ANNUAL_KEYS):
        return "annual"
    if any(k in t for k in GOVERNANCE_KEYS):
        return "governance"
    return "other"


def has_year_signal(text: str, year: int) -> bool:
    t = (text or "").lower()
    if year == 2024:
        pats = [r"\bfy\s?24\b", r"\b2024\b", r"\b2023[-/ ]24\b", r"\b24\b"]
    else:
        pats = [r"\bfy\s?25\b", r"\b2025\b", r"\b2024[-/ ]25\b", r"\b25\b"]
    return any(re.search(p, t) for p in pats)


def nav_priority(text: str, url: str) -> int:
    m = (text + " " + url).lower()
    p = 0
    if any(k in m for k in ["sustainability", "esg", "climate"]):
        p += 5
    if any(k in m for k in ["report", "reports"]):
        p += 4
    if any(k in m for k in ["investor", "financial", "shareholder", "governance"]):
        p += 2
    return p


def seed_urls(website: str) -> list[str]:
    w = website.rstrip("/")
    return [
        w + "/",
        w + "/sustainability",
        w + "/esg",
        w + "/reports",
        w + "/annual-reports",
        w + "/investors",
        w + "/investor-centre",
        w + "/investor-center",
        w + "/financial-reports",
        w + "/shareholders",
        w + "/governance",
    ]


def crawl_candidates(
    session: requests.Session,
    website: str,
    max_pages: int = 30,
    timeout: int = 25,
    max_depth: int = 2,
) -> list[Candidate]:
    base_domain = domain_of(website)
    queue: list[tuple[str, int]] = [(u, 0) for u in seed_urls(website)]
    seen_pages: set[str] = set()
    seen_cands: set[str] = set()
    candidates: list[Candidate] = []

    while queue and len(seen_pages) < max_pages:
        queue.sort(key=lambda x: -nav_priority("", x[0]))
        url, depth = queue.pop(0)
        if url in seen_pages:
            continue
        if not same_or_subdomain(url, base_domain):
            continue
        seen_pages.add(url)

        html = fetch_html(session, url, timeout=timeout)
        if not html:
            continue

        src_title = page_title_from_html(html)
        links = extract_links(html, url)
        links.sort(key=lambda x: -nav_priority(x[1], x[0]))

        for link, text, parent_text in links:
            m = (text + " " + parent_text + " " + link + " " + src_title).lower()

            # Collect likely target docs/pages.
            if ".pdf" in link.lower() or any(k in m for k in NAV_KEYWORDS):
                key = link.strip()
                if key not in seen_cands:
                    candidates.append(
                        Candidate(
                            url=link,
                            title=text,
                            source=url,
                            context=f"{src_title} {parent_text}",
                        )
                    )
                    seen_cands.add(key)

            # Continue BFS only on promising same-domain pages.
            if depth < max_depth and same_or_subdomain(link, base_domain):
                if any(k in m for k in NAV_KEYWORDS):
                    queue.append((link, depth + 1))

    return candidates


def decode_ddg_result_url(url: str) -> str:
    # DDG html results often use /l/?uddg=<encoded-target>.
    try:
        pu = urlparse(url)
        if pu.path == "/l/" and pu.query:
            q = parse_qs(pu.query)
            uddg = q.get("uddg", [])
            if uddg:
                return unquote(uddg[0])
    except Exception:
        pass
    return url


def ddg_search(session: requests.Session, query: str, max_results: int = 10) -> list[Candidate]:
    url = "https://duckduckgo.com/html/"
    try:
        r = session.get(url, params={"q": query}, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return []
    except Exception:
        return []

    soup = BeautifulSoup(r.text, "html.parser")
    out: list[Candidate] = []
    for a in soup.select("a.result__a"):
        href = (a.get("href") or "").strip()
        title = normalize_space(a.get_text(" ", strip=True))
        if not href:
            continue
        target = decode_ddg_result_url(href)
        out.append(Candidate(url=target, title=title, source="ddg", context=title))
        if len(out) >= max_results:
            break
    return out


def build_fallback_queries(company_name: str, asx_code: str, year: int, website: str) -> Iterable[str]:
    base = normalize_space(company_name)
    code = (asx_code or "").upper().strip()
    dom = domain_of(website)
    yield f"site:{dom} {year} sustainability report pdf"
    yield f"site:{dom} {year} annual report pdf"
    yield f"{base} {code} FY{str(year)[-2:]} sustainability report pdf"
    yield f"{base} {code} {year} annual report pdf"
    yield f"site:listcorp.com {code} {year} annual report"
    yield f"site:asx.com.au {code} {year} annual report pdf"


def score_candidate(c: Candidate, year: int, website: str) -> tuple:
    text = candidate_text(c).lower()
    rtype = classify_report_type(text)
    if rtype == "quarterly":
        return (-999, 0, 0, 0, 0, 0)
    type_score = {"sustainability": 6, "annual": 4, "governance": 2, "other": 0}.get(rtype, 0)
    year_score = 3 if has_year_signal(text, year) else 0
    pdf_score = 2 if ".pdf" in c.url.lower() else 0
    domain_score = 2 if same_or_subdomain(c.url, domain_of(website)) else 0
    keyword_score = sum(
        1
        for k in ["sustainability", "esg", "annual", "report", "governance", "climate"]
        if k in text
    )
    return (type_score, year_score, pdf_score, domain_score, keyword_score, -len(c.url))


def pick_for_year(candidates: list[Candidate], year: int, website: str) -> tuple[str, str]:
    if not candidates:
        return "", ""

    # First pass: strict year signal.
    strict = [c for c in candidates if has_year_signal(candidate_text(c), year)]
    pool = strict if strict else candidates

    # Keep only meaningful types for final pick.
    typed = [c for c in pool if classify_report_type(candidate_text(c)) in ("sustainability", "annual", "governance")]
    if not typed:
        return "", ""

    best = max(typed, key=lambda c: score_candidate(c, year, website))
    best_type = classify_report_type(candidate_text(best))
    return best_type, best.url


def ai_pick_for_year(
    candidates: list[Candidate],
    year: int,
    website: str,
    company_name: str,
    asx_code: str,
    models: list[str],
    api_key: str,
    base_url: str,
    top_k: int = 25,
) -> tuple[str, str, float, str]:
    """
    Use the LLM to semantically rerank the candidate set.
    Return (report_type, url, confidence, reason).
    """
    if not candidates or not api_key or not models:
        return "", "", 0.0, ""

    ranked = sorted(candidates, key=lambda c: score_candidate(c, year, website), reverse=True)[:top_k]
    if not ranked:
        return "", "", 0.0, ""

    lines = []
    for i, c in enumerate(ranked, start=1):
        lines.append(
            f"{i}. title={truncate_text(c.title,120)} | url={c.url} | "
            f"source={c.source} | context={truncate_text(c.context,140)}"
        )

    system_prompt = (
        "You are a strict financial disclosure analyst. "
        "Pick the best URL for target fiscal year with priority: "
        "sustainability > annual > governance. "
        "Avoid quarterly/interim docs. "
        "Use context and title, not only URL. "
        "Return JSON only."
    )
    user_prompt = (
        f"Company: {company_name} ({asx_code})\n"
        f"Official website: {website}\n"
        f"Target year: {year}\n\n"
        "Candidates:\n"
        + "\n".join(lines)
        + "\n\n"
        "Output JSON schema:\n"
        '{"report_type":"sustainability|annual|governance|","url":"<one candidate url or empty>",'
        '"confidence":0.0,"reason":"short reason"}'
    )

    endpoint = base_url.rstrip("/") + "/chat/completions"
    last_reason = ""
    obj = None
    used_model = ""
    for model in models:
        used_model = model
        try:
            resp = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=45,
            )
            if resp.status_code != 200:
                last_reason = f"{model}:http_{resp.status_code}"
                if should_rotate_model(resp.status_code, resp.text):
                    continue
                return "", "", 0.0, last_reason

            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if not content:
                last_reason = f"{model}:empty_response"
                continue
            obj = json.loads(content)
            break
        except Exception as e:
            last_reason = f"{model}:error:{e}"
            continue

    if obj is None:
        return "", "", 0.0, f"ai_all_models_failed:{last_reason}"

    rtype = str(obj.get("report_type", "") or "").strip().lower()
    url = str(obj.get("url", "") or "").strip()
    reason = str(obj.get("reason", "") or "").strip()
    try:
        conf = float(obj.get("confidence", 0.0) or 0.0)
    except Exception:
        conf = 0.0

    if rtype not in {"sustainability", "annual", "governance", ""}:
        rtype = ""
    valid_urls = {c.url for c in ranked}
    if url and url not in valid_urls:
        return "", "", 0.0, "ai_url_not_in_candidates"

    reason2 = f"{used_model}: {reason}" if reason else used_model
    return rtype, url, conf, reason2


def normalize_website(v: str) -> str:
    s = (v or "").strip()
    if not s:
        return ""
    if s == "[no website found]":
        return ""
    if s.startswith("http://") or s.startswith("https://"):
        return s
    return f"https://{s.lstrip('/')}"


def main() -> None:
    load_env_if_present(".env")
    ap = argparse.ArgumentParser(description="Find FY24/FY25 ESG/Annual report URLs from company websites.")
    ap.add_argument("-i", "--input", default=DEFAULT_INPUT_CSV, help="Input CSV with company_website")
    ap.add_argument("--start", type=int, default=DEFAULT_START_INDEX, help="Start row index (0-based)")
    ap.add_argument("--max-reports", type=int, default=None, help="Only process first N rows after --start")
    ap.add_argument("--ai-rerank", action="store_true", help="Use OpenAI to rerank FY24/FY25 candidates")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.start > 0:
        df = df.iloc[args.start:].reset_index(drop=True)
    if args.max_reports:
        df = df.head(args.max_reports)

    out_rows = []
    total = len(df)
    out_path = DEFAULT_OUTPUT_CSV

    session = requests.Session()
    session.headers.update(HEADERS)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    ai_base_url = os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_AI_BASE_URL
    ai_models = build_model_pool(
        cli_models="",
        cli_model="",
        env_models=os.getenv("OPENAI_MODELS", ""),
        env_fallback_models=os.getenv("OPENAI_FALLBACK_MODELS", ""),
        env_model=os.getenv("OPENAI_MODEL", ""),
    )
    if not ai_models:
        ai_models = ["gpt-4.1-mini"]
    if args.ai_rerank and not api_key:
        print("[WARN] --ai-rerank enabled but OPENAI_API_KEY is missing; fallback to heuristic.", flush=True)
        args.ai_rerank = False

    for idx, row in df.iterrows():
        company_id = str(row.get("company_id", "")).strip()
        asx_code = str(row.get("asx_code", "")).strip().upper()
        company_name = str(row.get("company_name", "")).strip()
        website = normalize_website(str(row.get("company_website", "")).strip())

        print(f"[{idx+1}/{total}] {asx_code} - {company_name}", flush=True)

        fy24_type, fy24_url = "", ""
        fy25_type, fy25_url = "", ""

        candidates: list[Candidate] = []
        if website:
            candidates.extend(
                crawl_candidates(
                    session=session,
                    website=website,
                    max_pages=DEFAULT_MAX_PAGES,
                    timeout=DEFAULT_TIMEOUT_SEC,
                    max_depth=DEFAULT_MAX_DEPTH,
                )
            )

        all_candidates = list(candidates)
        fy24_type, fy24_url = pick_for_year(candidates, 2024, website)
        fy25_type, fy25_url = pick_for_year(candidates, 2025, website)

        # Search fallback for missing years only.
        if website and (not fy24_url or not fy25_url):
            miss_years = []
            if not fy24_url:
                miss_years.append(2024)
            if not fy25_url:
                miss_years.append(2025)

            ext_candidates = []
            for y in miss_years:
                for q in build_fallback_queries(company_name, asx_code, y, website):
                    ext_candidates.extend(ddg_search(session, q, max_results=8))
                    time.sleep(0.15)

            merged = candidates + ext_candidates
            all_candidates = merged
            if not fy24_url:
                fy24_type, fy24_url = pick_for_year(merged, 2024, website)
            if not fy25_url:
                fy25_type, fy25_url = pick_for_year(merged, 2025, website)

        if args.ai_rerank and website and all_candidates:
            ai24_type, ai24_url, ai24_conf, _ai24_reason = ai_pick_for_year(
                candidates=all_candidates,
                year=2024,
                website=website,
                company_name=company_name,
                asx_code=asx_code,
                models=ai_models,
                api_key=api_key,
                base_url=ai_base_url,
                top_k=DEFAULT_AI_TOP_K,
            )
            if ai24_url:
                if not fy24_url:
                    fy24_type, fy24_url = ai24_type, ai24_url
                elif ai24_conf >= DEFAULT_AI_MIN_CONFIDENCE:
                    fy24_type, fy24_url = ai24_type, ai24_url

            ai25_type, ai25_url, ai25_conf, _ai25_reason = ai_pick_for_year(
                candidates=all_candidates,
                year=2025,
                website=website,
                company_name=company_name,
                asx_code=asx_code,
                models=ai_models,
                api_key=api_key,
                base_url=ai_base_url,
                top_k=DEFAULT_AI_TOP_K,
            )
            if ai25_url:
                if not fy25_url:
                    fy25_type, fy25_url = ai25_type, ai25_url
                elif ai25_conf >= DEFAULT_AI_MIN_CONFIDENCE:
                    fy25_type, fy25_url = ai25_type, ai25_url

        out_rows.append(
            {
                "company_id": company_id,
                "asx_code": asx_code,
                "company_name": company_name,
                "FY24_report_type": fy24_type,
                "FY2024_URL": fy24_url,
                "FY25_report_type": fy25_type,
                "FY2025_URL": fy25_url,
                "company_website": website,
            }
        )

        if (idx + 1) % 10 == 0:
            pd.DataFrame(out_rows).to_csv(out_path, index=False)
            print(f"Saved progress: {idx+1}/{total}", flush=True)
        time.sleep(DEFAULT_SLEEP_SEC)

    pd.DataFrame(out_rows).to_csv(out_path, index=False)
    print("Done:", out_path, flush=True)


if __name__ == "__main__":
    main()
