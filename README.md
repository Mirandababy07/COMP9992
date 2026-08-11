# ESG Performance Database for Australian Listed Companies

## Overview
This project builds a prototype ESG performance database for Australian listed companies by combining:

- structured ESG indicator libraries (`AASB S1`, `AASB S2`, `SASB`, `GRI`)
- unstructured corporate disclosures such as annual reports and sustainability reports

The system implements an LLM-assisted pipeline that:

1. discovers company websites and report links,
2. downloads and screens report PDFs,
3. classifies report-specific industry / framework context,
4. extracts item-level ESG evidence from PDFs,
5. computes framework-level and overall report scores, and
6. stores outputs in a SQLite database for querying and benchmarking.

The final prototype supports both:

- item-level records with provenance (`file`, `page`, `context`, `value`, `report_unit`, signal flags), and
- report-level scores across multiple ESG dimensions.

## Repository Structure
```text
COMP9991/
├─ standards/                         # AASB / SASB / GRI item libraries and mappings
├─ data/                              # Downloaded PDF reports
├─ outputs/
│  ├─ parsed_csv/                     # item-level extraction CSV
│  ├─ parsed_csv_gt/                  # Item-level extracted CSV files - after gt
│  ├─ report_scores_json/             # Report-level score JSON files
│  ├─ report_scores_summary.csv       # Flat summary of report scores
│  ├─ unit_llm_audit/                 # Unit compatibility audit outputs
│  └─ esg.db                          # SQLite database
├─ listed_sampling.xlsx               # Initial sampled ASX company list
├─ company_websites.csv               # Discovered company website links
├─ listed_sampling_with_websites.csv  # Sample list merged with website links
├─ manifest*.csv                      # Manifest files across pipeline stages
├─ prompt_v7_api.txt                    # extraction/classification prompt (API mode)
├─ build_sqlite.py                    # Build / reload SQLite database
├─ query_sqlite.py                    # Database query interface
├─ score_reports_from_csv.py          # Report scoring from parsed CSV files
└─ *.py                               # Pipeline scripts
```

----------------------------------------------------------------------------
## End-to-End Pipeline

### 1. Discover company websites
Script:

```bash
python discover_company_websites_playwright.py -i listed_sampling.xlsx
```

Main outputs:

- `company_websites.csv`
- `listed_sampling_with_websites.xlsx`

### 2. Merge website results back into the sample table
Script:

```bash
python merge.py
```

Main output:

- `listed_sampling_with_websites.csv`

### 3. Discover report URLs
Script:

```bash
python find_esg_rps_v1.py -i listed_sampling_with_websites.csv --ai-rerank
```

Main output:

- `esg_rps_found.csv`

After manual review, the cleaned report-link file used downstream is:

- `esg_report_links_v0.csv`

### 4. Convert report links to a manifest
Script:

```bash
python to_manifest.py -i esg_report_links_v0.csv
```

Main output:

- `manifest.csv`

### 5. Download PDFs
Script:

```bash
python download_reports.py -i manifest.csv
```

Main outputs:

- downloaded PDF files under `data/`
- updated `manifest.csv`

### 6. Assess PDF usability
Script:

```bash
python assess_reports.py -i manifest.csv
```

Main output:

- updated `manifest.csv`, later cleaned to `manifest_v1.csv`

### 7. Select reports and classify industry/framework context
Scripts:

```bash
python split_manifest_p1_p2.py -i manifest_v1.csv
python classify_manifest_p1.py -i manifest_p1.csv -o manifest_p1_classified.csv
```

Main outputs:

- `manifest_p1.csv`
- `manifest_p2.csv`
- `manifest_p1_classified.csv`
- manually reviewed `manifest_p1_classified_v1.csv`

### 8. Generate report-specific item templates
Script:

```bash
python export_report_items_csv.py -i manifest_p1_classified_v1.csv
```

Main output:

- report-specific item templates in `data/part1/`

### 9. Parse reports and produce item-level extraction results
Script:

```bash
python batch_parse_manifest_p1_euler.py -i manifest_p1_classified_v1.csv --qc-report
```

Main outputs:

- `outputs/parsed_csv/`
- `outputs/qc_reports/`

`outputs/parsed_csv_gt/` is the manually corrected version of `outputs/parsed_csv/` and is used as the default scoring input.

----------------------------------------------------------------------------
## Scoring
Script:

```bash
python score_reports_from_csv.py -i outputs/parsed_csv_gt
```

Main outputs:

- `outputs/report_scores_json/*.score.json`
- `outputs/report_scores_summary.csv`

### Framework-level scoring
Each framework score is computed from five dimensions:

- Coverage
- Depth
- Quantification & Targetability
- Verifiability & Internal Accuracy
- Comparability & Reporting Consistency

Framework score formula:

- `0.25 * Coverage`
- `0.20 * Depth`
- `0.20 * QT`
- `0.25 * VI`
- `0.10 * CR`

### Overall score

If `GRI` is available:

- `0.65 * AASB S2 + 0.15 * AASB S1 + 0.10 * SASB + 0.10 * GRI`

If `GRI` is not available:

- `0.65 * AASB S2 + 0.20 * AASB S1 + 0.15 * SASB`

The scoring output also stores overall dimension-level scores:

- `overall_coverage_score`
- `overall_depth_score`
- `overall_quantification_targetability_score`
- `overall_verifiability_internal_accuracy_score`
- `overall_comparability_reporting_consistency_score`


----------------------------------------------------------------------------
## SQLite Database
Build the database with:

```bash
python build_sqlite.py
```

Main output:

- `outputs/esg.db`

### Tables
The database stores two main tables:

#### `item_scores`
One row per metric / item, including:

- report metadata (`file_name`, `company_id`, `company_name`, `asx_code`, `report_year`, `report_type`)
- framework / metric identifiers (`framework`, `code`, `metric`)
- disclosure fields (`disclosure`, `expected`, `confidence`)
- extracted evidence fields (`value`, `report_unit`, `page`, `context`)
- signal-level binary fields for depth / quantification / accuracy / comparability
- `source_csv` for provenance back to the parsed item-level CSV

#### `report_scores`
One row per report, including:

- report metadata (`company_id`, `company_name`, `asx_code`, `report_year`, `report_type`, `file_name`)
- framework-level scores (`aasb_s2_score`, `aasb_s1_score`, `sasb_score`, `gri_score`)
- `overall_score`
- `sasb_industry`
- overall dimension-level scores
- `has_gri`
- `source_json` for provenance back to the report-level score JSON

----------------------------------------------------------------------------
## Query Interface
Script:

```bash
python query_sqlite.py
```

### 1. Report-level score
```bash
python query_sqlite.py --mode report --asx-code BHP --year 2025
```

### 2. Low-disclosure expected items
```bash
python query_sqlite.py --mode low_items --framework "AASB S2" --low-items-limit 20
```

### 3. Compare one metric code across reports
```bash
python query_sqlite.py --mode code_compare --code AASBS2-MT-03 --compare-limit 50
```

### 4. Item-level detail for one company and year
```bash
python query_sqlite.py --mode item_detail --asx-code BHP --year 2024 --item-limit 10
python query_sqlite.py --mode item_detail --asx-code BHP --year 2024 --code AASBS2-GOV-01 --item-limit 10
```

### 5. Show one sample item-level row
```bash
python query_sqlite.py --mode sample_item
```

### 6. Average report scores
These queries support combined filters:

- `--filter-year`
- `--filter-report-type`
- `--filter-sasb-industry`

```bash
python query_sqlite.py --mode avg_scores
python query_sqlite.py --mode avg_scores --filter-year 2025
python query_sqlite.py --mode avg_scores --filter-report-type annual
python query_sqlite.py --mode avg_scores --filter-sasb-industry "Metals & Mining"
python query_sqlite.py --mode avg_scores --filter-year 2025 --filter-report-type annual --filter-sasb-industry "Metals & Mining"
```

### 7. Query one overall dimension
Supported dimensions:

- `coverage`
- `depth`
- `qt`
- `vi`
- `cr`

```bash
python query_sqlite.py --mode dimension_scores --dimension coverage --avg-limit 20
python query_sqlite.py --mode dimension_scores --dimension depth --filter-year 2025 --filter-report-type annual --avg-limit 20
python query_sqlite.py --mode dimension_scores --dimension coverage --filter-asx-code BHP --avg-limit 20
```

### 8. Lowest-scoring report outliers
```bash
python query_sqlite.py --mode low_score_outliers --avg-limit 10
python query_sqlite.py --mode low_score_outliers --filter-year 2025 --filter-report-type sustainability --avg-limit 10
```

### 9. Scores for all reports within one SASB industry
```bash
python query_sqlite.py --mode industry_scores --filter-sasb-industry "Metals & Mining" --avg-limit 50
python query_sqlite.py --mode industry_scores --filter-sasb-industry "Metals & Mining" --filter-year 2024 --filter-report-type annual --avg-limit 50
```

### 10. Web viewer
Install dependencies (if not already):

```bash
pip install -r requirements.txt
```

Launch a local browser UI that exposes all query modes above:

```bash
python db_viewer.py
```

Open `http://127.0.0.1:8765` in the browser.


