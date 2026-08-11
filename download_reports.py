import argparse
import re
from pathlib import Path

import pandas as pd
import requests

# Config
DEFAULT_INPUT_MANIFEST = "manifest.csv"
DEFAULT_WIDE_CSV = "esg_report_links_v0.csv"
DEFAULT_DATA_DIR = "data"
DEFAULT_DEBUG_DIR = "debug"
DEFAULT_TIMEOUT_SEC = 90
DEFAULT_SAVE_EVERY = 10


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}


def _clean(v) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def _slug(s: str) -> str:
    x = re.sub(r"[^A-Za-z0-9]+", "_", (s or "").strip())
    x = re.sub(r"_+", "_", x).strip("_")
    return x or "unknown"


def _norm_type(s: str) -> str:
    t = (s or "").lower()
    if any(k in t for k in ["sustainability", "esg", "impact", "responsibility", "csr"]):
        return "sustainability"
    if any(k in t for k in ["annual", "integrated", "financial", "4e"]):
        return "annual"
    if any(k in t for k in ["governance", "modern slavery", "4g"]):
        return "governance"
    return _slug(t) if t else "other"


def _should_download(v: str) -> bool:
    s = (v or "").strip().lower()
    return s in {"", "n", "nan", "none"}


def _download_pdf(url: str, out_path: Path, timeout: int = 90) -> tuple[bool, str]:
    try:
        with requests.get(
            url,
            headers=HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        ) as r:
            if r.status_code != 200:
                return False, f"status_{r.status_code}"

            ctype = (r.headers.get("Content-Type", "") or "").lower()

            out_path.parent.mkdir(parents=True, exist_ok=True)

            first_chunk = b""
            wrote_any = False

            with open(out_path, "wb") as f:
                for i, chunk in enumerate(r.iter_content(chunk_size=8192)):
                    if not chunk:
                        continue
                    if i == 0:
                        first_chunk = chunk
                    f.write(chunk)
                    wrote_any = True

            looks_pdf = (
                "pdf" in ctype
                or url.lower().split("?")[0].endswith(".pdf")
                or first_chunk.startswith(b"%PDF")
            )

            if not wrote_any:
                try:
                    out_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return False, "empty_file"

            if not looks_pdf:
                try:
                    out_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return False, f"not_pdf (content-type={ctype})"

            if not out_path.exists() or out_path.stat().st_size == 0:
                return False, "empty_file_after_write"

            return True, "ok"

    except requests.exceptions.Timeout:
        return False, "timeout"
    except requests.exceptions.RequestException as e:
        return False, f"request_error: {e}"
    except Exception as e:
        return False, f"exception: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Download PDFs for manifest rows with empty/N download status.")
    ap.add_argument("-i", "--input", default=DEFAULT_INPUT_MANIFEST, help="Manifest CSV path")
    args = ap.parse_args()

    mf_path = Path(args.input)
    df = pd.read_csv(mf_path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    for c in ["pdf_downloaded", "file_name", "report_year", "pdf_url", "company_id", "asx_code", "report_type"]:
        if c not in df.columns:
            df[c] = ""

    data_dir = Path(DEFAULT_DATA_DIR)
    debug_dir = Path(DEFAULT_DEBUG_DIR)
    debug_dir.mkdir(parents=True, exist_ok=True)

    updates: dict[tuple[str, str], str] = {}  # (company_id, year) -> Y/N
    failure_rows = []
    success_count = 0
    fail_count = 0
    processed = 0
    interrupted = False

    pending_idx = [i for i, rr in df.iterrows() if _should_download(_clean(rr.get("pdf_downloaded", "")))]
    total_pending = len(pending_idx)
    print(f"Pending downloads: {total_pending}", flush=True)

    try:
        for i in pending_idx:
            r = df.loc[i]
            status = _clean(r.get("pdf_downloaded", ""))
            if not _should_download(status):
                continue

            pdf_url = _clean(r.get("pdf_url", ""))
            company_id_raw = _clean(r.get("company_id", ""))
            asx_code_raw = _clean(r.get("asx_code", ""))
            report_type_raw = _clean(r.get("report_type", ""))
            year = _clean(r.get("report_year", ""))

            company_id = _slug(company_id_raw)
            asx_code = _slug(asx_code_raw).upper()
            rtype = _norm_type(report_type_raw)

            if not year:
                year = "unknown"

            file_name = f"{company_id}_{asx_code}_FY{year}_{rtype}.pdf"
            year_folder = f"FY{year}" if year.isdigit() else "unknown"
            out_path = data_dir / year_folder / file_name

            # Keep the expected filename so manual re-downloads remain easy.
            df.at[i, "file_name"] = file_name

            if not pdf_url:
                df.at[i, "pdf_downloaded"] = "N"
                failure_rows.append(
                    {
                        "company_id": company_id_raw,
                        "asx_code": asx_code_raw,
                        "report_year": year,
                        "report_type": report_type_raw,
                        "pdf_url": pdf_url,
                        "file_name": file_name,
                        "failure_reason": "missing_pdf_url",
                    }
                )
                fail_count += 1
                processed += 1
                if DEFAULT_SAVE_EVERY > 0 and processed % DEFAULT_SAVE_EVERY == 0:
                    df.to_csv(mf_path, index=False, encoding="utf-8-sig")
                    print(
                        f"[progress] {processed}/{total_pending} processed | success={success_count} fail={fail_count} (saved manifest)",
                        flush=True,
                    )
                continue

            if out_path.exists() and out_path.stat().st_size > 0:
                ok, reason = True, "already_exists"
            else:
                ok, reason = _download_pdf(pdf_url, out_path, timeout=DEFAULT_TIMEOUT_SEC)

            df.at[i, "pdf_downloaded"] = "Y" if ok else "N"
            if ok:
                success_count += 1
            else:
                fail_count += 1

            if year.isdigit() and company_id_raw:
                updates[(company_id_raw, year)] = "Y" if ok else "N"

            if not ok:
                failure_rows.append(
                    {
                        "company_id": company_id_raw,
                        "asx_code": asx_code_raw,
                        "report_year": year,
                        "report_type": report_type_raw,
                        "pdf_url": pdf_url,
                        "file_name": file_name,
                        "failure_reason": reason,
                    }
                )

            processed += 1
            if DEFAULT_SAVE_EVERY > 0 and processed % DEFAULT_SAVE_EVERY == 0:
                df.to_csv(mf_path, index=False, encoding="utf-8-sig")
                print(
                    f"[progress] {processed}/{total_pending} processed | success={success_count} fail={fail_count} (saved manifest)",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\n[WARN] Interrupted by user. Saving current progress...", flush=True)

    df.to_csv(mf_path, index=False, encoding="utf-8-sig")
    print(f"Updated manifest: {mf_path}")
    print(
        f"Download summary: processed={processed}/{total_pending}, success={success_count}, fail={fail_count}",
        flush=True,
    )

    # Write failure log.
    if failure_rows:
        fail_df = pd.DataFrame(
            failure_rows,
            columns=[
                "company_id",
                "asx_code",
                "report_year",
                "report_type",
                "pdf_url",
                "file_name",
                "failure_reason",
            ],
        )
        fail_path = debug_dir / "download_failures.csv"
        fail_df.to_csv(fail_path, index=False, encoding="utf-8-sig")
        print(f"Saved download failures: {fail_path}")

    # Update wide table: keep only the two year-specific columns.
    wide_path = Path(DEFAULT_WIDE_CSV)
    if wide_path.exists():
        wdf = pd.read_csv(wide_path, dtype=str)
        wdf.columns = [str(c).strip() for c in wdf.columns]

        if "company_id" not in wdf.columns:
            print(f"[WARN] skip wide update: company_id missing in {wide_path}")
            return

        for c in ["FY2024_pdf_downloaded", "FY2025_pdf_downloaded"]:
            if c not in wdf.columns:
                wdf[c] = ""

        for j, rr in wdf.iterrows():
            cid = _clean(rr.get("company_id", ""))
            if not cid:
                continue

            y24 = updates.get((cid, "2024"), _clean(rr.get("FY2024_pdf_downloaded", "")))
            y25 = updates.get((cid, "2025"), _clean(rr.get("FY2025_pdf_downloaded", "")))

            if y24:
                wdf.at[j, "FY2024_pdf_downloaded"] = y24
            if y25:
                wdf.at[j, "FY2025_pdf_downloaded"] = y25

        wdf.to_csv(wide_path, index=False, encoding="utf-8-sig")
        print(f"Updated wide CSV: {wide_path}")

    if interrupted:
        print("Resume tip: rerun the same command; rows with pdf_downloaded=Y will be skipped.", flush=True)


if __name__ == "__main__":
    main()