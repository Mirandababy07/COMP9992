import argparse
from pathlib import Path

import pandas as pd


PRIORITY_RANK = {
    "high": 3,
    "medium": 2,
    "low": 1,
}

# Config
DEFAULT_INPUT_MANIFEST = "manifest_v1.csv"
DEFAULT_OUTPUT_P1 = "manifest_p1.csv"
DEFAULT_OUTPUT_P2 = "manifest_p2.csv"


def split_manifest(input_csv: Path, out_p1: Path, out_p2: Path) -> None:
    df = pd.read_csv(input_csv)
    group_col = "company_id"
    year_col = "report_year" if "report_year" in df.columns else "year"

    # Preserve original order as stable tie-break fallback.
    df = df.copy()
    df["_orig_idx"] = range(len(df))

    # parse_status: prefer "ok".
    df["_ok_rank"] = (
        df["parse_status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("ok")
        .astype(int)
    )

    # priority: high > medium > low
    df["_priority_rank"] = (
        df["priority"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(PRIORITY_RANK)
        .astype(int)
    )

    # Year tie-break: prefer newer year (2025 over 2024).
    df["_year_rank"] = pd.to_numeric(df[year_col], errors="raise").astype(int)

    # Sort within each company and keep the top row as p1.
    sort_cols = [group_col, "_ok_rank", "_priority_rank", "_year_rank", "_orig_idx"]
    df_sorted = df.sort_values(
        by=sort_cols,
        ascending=[True, False, False, False, True],
        kind="mergesort",  # Stable sort.
    )

    p1 = df_sorted.groupby(group_col, as_index=False, sort=False).head(1).copy()
    p1_idx = set(p1["_orig_idx"].tolist())
    p2 = df[~df["_orig_idx"].isin(p1_idx)].copy()

    # Restore original order for easier comparison.
    p1 = p1.sort_values(by="_orig_idx", ascending=True)
    p2 = p2.sort_values(by="_orig_idx", ascending=True)

    # Drop helper columns before export.
    drop_cols = ["_orig_idx", "_ok_rank", "_priority_rank", "_year_rank"]
    p1 = p1.drop(columns=[c for c in drop_cols if c in p1.columns])
    p2 = p2.drop(columns=[c for c in drop_cols if c in p2.columns])

    out_p1.parent.mkdir(parents=True, exist_ok=True)
    out_p2.parent.mkdir(parents=True, exist_ok=True)
    p1.to_csv(out_p1, index=False)
    p2.to_csv(out_p2, index=False)

    print(f"Done: {input_csv}")
    print(f"Group key: {group_col}")
    print(f"P1 (one best row per company): {len(p1)} -> {out_p1}")
    print(f"P2 (remaining rows): {len(p2)} -> {out_p2}")


def main():
    ap = argparse.ArgumentParser(
        description="Split manifest by company: keep one best row in P1 and put the rest in P2."
    )
    ap.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT_MANIFEST,
        help=f"Input manifest CSV (default: {DEFAULT_INPUT_MANIFEST})",
    )
    args = ap.parse_args()

    split_manifest(
        input_csv=Path(args.input),
        out_p1=Path(DEFAULT_OUTPUT_P1),
        out_p2=Path(DEFAULT_OUTPUT_P2),
    )


if __name__ == "__main__":
    main()

