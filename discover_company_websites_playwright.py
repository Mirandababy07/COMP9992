import argparse
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import pandas as pd

# Domains to skip.
BAD_DOMAINS = {
    "asx.com.au",
    "www.asx.com.au",
    "www2.asx.com.au",
    "marketindex.com.au",
    "announcements.asx.com.au",
    "chartworks.io",
    "www.chartworks.io",
    "cookiepro.com",
    "www.cookiepro.com",
    "onetrust.com",
    "www.onetrust.com",
    "markitdigital.com",
    "cdn-api.markitdigital.com",
    "cdn.markitdigital.com",
    "markitcdn.com",
    "content.markitcdn.com",
    "swiftype.com",
    "api.swiftype.com",
    "cloudfront.net",
    "google.com",
    "www.google.com",
    "googletagmanager.com",
    "www.googletagmanager.com",
    "doubleclick.net",
    "cdn.datatables.net",
    "cdnjs.cloudflare.com",
    "jsdelivr.net",
    "cdn.jsdelivr.net",
    "facebook.com",
    "www.facebook.com",
    "linkedin.com",
    "www.linkedin.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "www.instagram.com",
    "youtube.com",
    "www.youtube.com",
    "wikipedia.org",
    "www.wikipedia.org",
}

DEFAULT_OUT_XLSX = "listed_sampling_with_websites.xlsx"
DEFAULT_WEBSITES_CSV = "company_websites.csv"
SLEEP_SEC_BETWEEN_COMPANIES = 1.0
WEBSITE_UNAVAILABLE = "[no website found]"

def domain_of(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower()
    except Exception:
        return ""


def normalize_company_name(name: str) -> str:
    s = (name or "").strip()
    s = re.sub(r"\.+$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def looks_like_website(url: str) -> bool:
    d = domain_of(url)
    if not d or "." not in d:
        return False
    if any(bad == d or d.endswith("." + bad) for bad in BAD_DOMAINS):
        return False
    return True

def score_url(url: str, asx_code: str, company_name: str) -> tuple:
    d = domain_of(url)
    url_l = url.lower()
    name = re.sub(r"[^a-z0-9]+", " ", normalize_company_name(company_name).lower()).strip()
    toks = [t for t in name.split() if len(t) >= 5][:4]
    name_hit = sum(1 for t in toks if t in url_l or t in d)
    code_hit = 1 if asx_code.lower() in url_l or asx_code.lower() in d else 0
    short_bonus = 1 if len(d) <= 22 else 0
    tld_bonus = 1 if any(d.endswith(tld) for tld in [".com", ".com.au", ".net", ".org", ".co", ".io"]) else 0
    www_bonus = 1 if d.startswith("www.") else 0
    return (name_hit, code_hit, short_bonus, tld_bonus, www_bonus, -len(url))


def extract_official_website_from_asx(asx_code: str,company_name: str,page,timeout_ms: int = 60000,) -> Optional[str]:
    code = (asx_code or "").strip().upper()
    if not code:
        return None

    url = f"https://www.asx.com.au/markets/company/{code}"

    # networkidle may hang, so use link count.
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

    try:
        page.wait_for_function("() => document.querySelectorAll('a[href^=\"http\"]').length >= 20", timeout=8000)
    except Exception:
        pass
    page.wait_for_timeout(800)

    hrefs = page.eval_on_selector_all("a[href]", "els => els.map(e => e.getAttribute('href')).filter(Boolean)")

    # 1) Link text has "website".
    website_hrefs = page.eval_on_selector_all(
        "a[href]",
        "els => els.filter(e => (e.innerText||'').toLowerCase().includes('website')).map(e => e.getAttribute('href')).filter(Boolean)",
    )
    # 2) "Website" is a nearby label.
    nearby_hrefs = page.evaluate(
        """
        (() => {
        const out = [];
        const nodes = Array.from(document.querySelectorAll('dt,span,div,label,p,th,td'));
        const isWebsiteLabel = (t) => {
            t = (t || '').trim().toLowerCase();
            return t === 'website' || t === 'web site' || t.includes('company website');
        };
        for (const n of nodes) {
            const t = (n.textContent || '').replace(/\\s+/g,' ').trim();
            if (!isWebsiteLabel(t)) continue;
            // Try the same row first.
            let container = n.closest('tr') || n.closest('dl') || n.parentElement;
            if (container) {
            const a = container.querySelector('a[href^=\"http\"]');
            if (a) out.push(a.getAttribute('href'));
            }
            // Then try next siblings.
            let sib = n.nextElementSibling;
            for (let i=0;i<3 && sib;i++) {
            const a = sib.querySelector && sib.querySelector('a[href^=\"http\"]');
            if (a) { out.push(a.getAttribute('href')); break; }
            sib = sib.nextElementSibling;
            }
        }
        return out.filter(Boolean);
        })()
        """
    )

    candidates = []
    for h in (website_hrefs + (nearby_hrefs or []) + hrefs):
        if not h:
            continue
        if h.startswith("//"):
            h = "https:" + h
        if not (h.startswith("http://") or h.startswith("https://")):
            continue
        if looks_like_website(h):
            candidates.append(h)

    if not candidates:
        return None

    best = max(candidates, key=lambda u: score_url(u, code, company_name))
    d = domain_of(best)
    return f"https://{d}/" if d else best


def main():
    ap = argparse.ArgumentParser(description="Batch extract official company websites from rendered ASX pages and write back to Excel")
    ap.add_argument("-i", "--input", required=True, help="Input listed_sampling.xlsx")
    ap.add_argument("-s", "--sheet", default="sample_250_listed", help="Sheet name")
    ap.add_argument("--headful", action="store_true", help="Launch visible browser (for debugging)")
    args = ap.parse_args()

    df = pd.read_excel(args.input, sheet_name=args.sheet)

    if "company_website" not in df.columns:
        df["company_website"] = ""

    done_codes = set()
    export_cols = [c for c in ("asx_code", "company_name", "company_website") if c in df.columns]
    existing_export_df = pd.DataFrame(columns=export_cols)

    if Path(DEFAULT_WEBSITES_CSV).exists():
        try:
            existing_df = pd.read_csv(DEFAULT_WEBSITES_CSV)
            existing_export_df = existing_df.reindex(columns=export_cols)
            for _, rr in existing_df.iterrows():
                c = str(rr.get("asx_code", "")).strip().upper()
                w = str(rr.get("company_website", "")).strip()
                if w.lower() == "nan":
                    w = ""
                # Saved URL or placeholder means done.
                if c and w:
                    done_codes.add(c)
                    df.loc[df["asx_code"].astype(str).str.upper() == c, "company_website"] = w
            print(f"Resume enabled: loaded {len(existing_df)} rows from {DEFAULT_WEBSITES_CSV}", flush=True)
        except Exception as e:
            print(f"[WARN] resume load failed: {e}", flush=True)

    def persist_csv() -> None:
        current_export_df = df[export_cols].copy()
        combined = pd.concat([existing_export_df, current_export_df], ignore_index=True)
        if "asx_code" in combined.columns:
            combined["asx_code"] = combined["asx_code"].astype(str).str.strip().str.upper()
            combined = combined.drop_duplicates(subset=["asx_code"], keep="last")
        combined.to_csv(DEFAULT_WEBSITES_CSV, index=False)

    try:
        from playwright.sync_api import sync_playwright  # pylint: disable=import-error
    except Exception:
        raise RuntimeError("Playwright is required: pip install playwright && playwright install chromium")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headful)
        context = browser.new_context(
            locale="en-AU",
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        )
        page = context.new_page()

        # Save from dataframes to avoid duplicate rows.
        for i, (idx, r) in enumerate(df.iterrows()):
            asx_code = str(r.get("asx_code", "")).strip()
            company_name = str(r.get("company_name", "")).strip()
            code_u = asx_code.strip().upper()

            if code_u in done_codes:
                continue

            existing = str(r.get("company_website", "")).strip()
            if existing and existing.lower() != "nan":
                website = existing
            else:
                try:
                    raw = extract_official_website_from_asx(
                        asx_code=asx_code,
                        company_name=company_name,
                        page=page,
                    )
                    website = (raw or "").strip()
                except Exception as e:
                    website = ""
                    print(f"[WARN] {asx_code}: failed to extract website: {e}", flush=True)
                if not website:
                    website = WEBSITE_UNAVAILABLE

            df.at[idx, "company_website"] = website
            if code_u and website:
                done_codes.add(code_u)

            if (i + 1) % 10 == 0:
                persist_csv()
                print(f"Progress: {i + 1}/{len(df)} (saved {DEFAULT_WEBSITES_CSV})", flush=True)

            time.sleep(SLEEP_SEC_BETWEEN_COMPANIES)

        context.close()
        browser.close()

    Path(DEFAULT_OUT_XLSX).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(DEFAULT_OUT_XLSX, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name=args.sheet)

    persist_csv()
    print("Done:", DEFAULT_OUT_XLSX, "and", DEFAULT_WEBSITES_CSV, flush=True)


if __name__ == "__main__":
    main()

