from collections import defaultdict
from pathlib import Path
import json
import pandas as pd


# ============================================================
# paths
# ============================================================

PARSER_DIR = Path("outputs/parsed_csv")
GT_DIR = Path("outputs/parsed_csv_gt")
OUTPUT_DIR = Path("outputs/evaluation/parser_vs_gt")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# columns
# ============================================================

SIGNAL_GROUPS = {
    "Depth": [
        "Depth_DefinitionPresent",
        "Depth_BoundaryPresent",
        "Depth_MethodPresent",
        "Depth_DisaggregationPresent",
    ],
    "Quantification": [
        "Quant_BaselinePresent",
        "Quant_TargetPresent",
        "Quant_TimeSeriesPresent",
    ],
    "Accuracy_Verifiability": [
        "Accuracy_InternalConsistencyPresent",
        "Accuracy_ExternalAssurancePresent",
    ],
    "Comparability": [
        "Comp_StandardizedMetricPresent",
        "Comp_TimeSeriesPresent",
    ],
}

ALL_SIGNALS = [col for cols in SIGNAL_GROUPS.values() for col in cols]

EXTRA_FIELDS = ["Page", "Context", "Value", "ReportUnit", "Confidence"]

DISCLOSURE_ORDER = {"not_disclosed": 0, "partially_disclosed": 1, "disclosed": 2, "high_quality_disclosed": 3}


# ============================================================
# functions
# ============================================================

def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def normalise_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def normalise_signal(series: pd.Series) -> pd.Series:
    s = normalise_text(series)
    return s.replace({"1.0": "1", "0.0": "0"})


def gt_key(path: Path) -> str:
    stem = path.stem
    return stem[:-3] if stem.endswith("_gt") else stem


def exact_consistency(parser_series, gt_series, signal=False):
    if signal:
        parser_values = normalise_signal(parser_series)
        gt_values = normalise_signal(gt_series)
    else:
        parser_values = normalise_text(parser_series)
        gt_values = normalise_text(gt_series)

    matches = parser_values == gt_values

    correct = int(matches.sum())
    total = len(matches)
    consistency = correct / total * 100

    return correct, total, consistency


def signal_metrics(parser_series, gt_series):
    pred = normalise_signal(parser_series)
    truth = normalise_signal(gt_series)

    tp = int(((pred == "1") & (truth == "1")).sum())
    fp = int(((pred == "1") & (truth == "0")).sum())
    fn = int(((pred == "0") & (truth == "1")).sum())
    tn = int(((pred == "0") & (truth == "0")).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision * 100, "recall": recall * 100, "f1": f1 * 100}


# ============================================================
# match parser and gt file
# ============================================================

parser_files = {path.stem: path for path in PARSER_DIR.glob("*.csv")}
gt_files = {gt_key(path): path for path in GT_DIR.glob("*.csv")}

matched_keys = sorted(set(parser_files) & set(gt_files))

print(f"Parser files: {len(parser_files)}")
print(f"GT files: {len(gt_files)}")
print(f"Matched reports: {len(matched_keys)}")


# ============================================================
# counters
# ============================================================

overall_counts = {"Expected": [0, 0], "Disclosure": [0, 0]}
signal_counts = {signal: [0, 0] for signal in ALL_SIGNALS}
signal_classification_counts = {
    signal: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for signal in ALL_SIGNALS
}
group_counts = {group: [0, 0] for group in SIGNAL_GROUPS}
extra_field_counts = {field: [0, 0] for field in EXTRA_FIELDS}

framework_counts = defaultdict(lambda: [0, 0])
transition_counts = defaultdict(int)

over_rating = 0
under_rating = 0

report_rows = []

total_items = 0


# ============================================================
# compare each report
# ============================================================

for key in matched_keys:
    parser_path = parser_files[key]
    gt_path = gt_files[key]

    parser_df = read_csv(parser_path)
    gt_df = read_csv(gt_path)

    if len(parser_df) != len(gt_df):
        raise ValueError(f"Row count mismatch for {key}: parser={len(parser_df)}, GT={len(gt_df)}")

    n_rows = len(parser_df)
    total_items += n_rows


    # expected
    correct, total, _ = exact_consistency(
        parser_df["Expected"],
        gt_df["Expected"],
    )
    overall_counts["Expected"][0] += correct
    overall_counts["Expected"][1] += total


    # disclosure
    correct, total, disclosure_pct = exact_consistency(
        parser_df["Disclosure"],
        gt_df["Disclosure"],
    )
    overall_counts["Disclosure"][0] += correct
    overall_counts["Disclosure"][1] += total

    parser_disclosure = normalise_text(parser_df["Disclosure"])
    gt_disclosure = normalise_text(gt_df["Disclosure"])


    # disclosure change (over / under)
    for pred, truth in zip(parser_disclosure, gt_disclosure):

        transition_counts[(pred, truth)] += 1

        if pred != truth and pred in DISCLOSURE_ORDER and truth in DISCLOSURE_ORDER:
            if DISCLOSURE_ORDER[pred] > DISCLOSURE_ORDER[truth]:
                over_rating += 1
            else:
                under_rating += 1


    # signal columns
    for signal in ALL_SIGNALS:
        correct, total, _ = exact_consistency(parser_df[signal], gt_df[signal], signal=True)
        signal_counts[signal][0] += correct
        signal_counts[signal][1] += total
        metrics = signal_metrics(parser_df[signal], gt_df[signal])
        signal_classification_counts[signal]["tp"] += metrics["tp"]
        signal_classification_counts[signal]["fp"] += metrics["fp"]
        signal_classification_counts[signal]["fn"] += metrics["fn"]
        signal_classification_counts[signal]["tn"] += metrics["tn"]

 
    # signal groups
    for group_name, columns in SIGNAL_GROUPS.items():
        for signal in columns:
            correct, total, _ = exact_consistency(
                parser_df[signal],
                gt_df[signal],
                signal=True,
            )

            group_counts[group_name][0] += correct
            group_counts[group_name][1] += total


    # page, context, value, etc
    for field in EXTRA_FIELDS:
        correct, total, _ = exact_consistency(parser_df[field], gt_df[field])
        extra_field_counts[field][0] += correct
        extra_field_counts[field][1] += total

    # by framework
    frameworks = gt_df["Framework"].fillna("").astype(str)

    for framework in frameworks.unique():
        mask = frameworks == framework
        matches = parser_disclosure[mask] == gt_disclosure[mask]
        framework_counts[framework][0] += int(matches.sum())
        framework_counts[framework][1] += int(mask.sum())


    # one row per report
    report_rows.append({"report": key, "items": n_rows, "disclosure_consistency": disclosure_pct})


# ============================================================
# make output tables
# ============================================================

def rows_from_counts(count_dict, name_column):
    rows = []
    for name, (correct, total) in count_dict.items():
        rows.append({
            name_column: name,
            "correct": correct,
            "total": total,
            "consistency": correct / total * 100,
        })
    return rows


overall_df = pd.DataFrame(rows_from_counts(overall_counts, "measure"))

signal_rows = []
for signal in ALL_SIGNALS:
    correct, total = signal_counts[signal]
    consistency = correct / total * 100
    counts = signal_classification_counts[signal]

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    precision = (tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0)
    recall = (tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0)

    signal_rows.append({
        "signal": signal,
        "correct": correct,
        "total": total,
        "consistency": consistency,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "positive_precision": precision,
        "positive_recall": recall,
        "positive_f1": f1,
    })

signal_df = pd.DataFrame(signal_rows).sort_values("positive_recall", ascending=True)

group_df = pd.DataFrame(rows_from_counts(group_counts, "signal_group")).sort_values("consistency", ascending=True)
extra_df = pd.DataFrame(rows_from_counts(extra_field_counts, "field")).sort_values("consistency", ascending=True)
framework_df = pd.DataFrame(rows_from_counts(framework_counts, "framework")).sort_values("consistency", ascending=True)

transition_rows = []
for (parser_label, gt_label), count in transition_counts.items():
    transition_rows.append({
        "parser_label": parser_label,
        "gt_label": gt_label,
        "count": count,
        "changed": parser_label != gt_label,
    })

transition_df = pd.DataFrame(transition_rows).sort_values("count", ascending=False)

report_df = pd.DataFrame(report_rows).sort_values("disclosure_consistency", ascending=True)


# ============================================================
# all signals total
# ============================================================

all_signal_correct = sum(correct for correct, total in signal_counts.values())
all_signal_total = sum(total for correct, total in signal_counts.values())
all_signal_consistency = all_signal_correct / all_signal_total * 100


# ============================================================
# save csv
# ============================================================

overall_df.to_csv(OUTPUT_DIR / "overall_consistency.csv", index=False)

signal_df.to_csv(OUTPUT_DIR / "signal_consistency.csv", index=False)
group_df.to_csv(OUTPUT_DIR / "signal_group_consistency.csv", index=False)
extra_df.to_csv(OUTPUT_DIR / "evidence_field_consistency.csv", index=False)
framework_df.to_csv(OUTPUT_DIR / "framework_consistency.csv", index=False)
transition_df.to_csv(OUTPUT_DIR / "disclosure_transitions.csv", index=False)

report_df.to_csv(OUTPUT_DIR / "report_consistency.csv", index=False)


# ============================================================
# save json
# ============================================================

summary = {
    "reports": len(matched_keys),
    "items": total_items,
    "expected_consistency": overall_counts["Expected"][0] / overall_counts["Expected"][1] * 100,
    "disclosure_consistency": overall_counts["Disclosure"][0] / overall_counts["Disclosure"][1] * 100,
    "all_signal_consistency": all_signal_consistency,
    "over_rating_count": over_rating,
    "under_rating_count": under_rating,
    "signal_group_consistency": {
        group: correct / total * 100 for group, (correct, total) in group_counts.items()
    },
    "framework_disclosure_consistency": {
        framework: correct / total * 100 for framework, (correct, total) in framework_counts.items()
    },
}

with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)


# ============================================================
# print result
# ============================================================

print("\n" + "=" * 60)
print("PARSER VS GT")
print("=" * 60)

print(f"Reports: {len(matched_keys)}")
print(f"Items: {total_items:,}")

print(f"Expected consistency: {summary['expected_consistency']:.2f}%")
print(f"Disclosure consistency: {summary['disclosure_consistency']:.2f}%")
print(f"All signal consistency: {summary['all_signal_consistency']:.2f}%")

print("\nSignal groups:")
for group, value in summary["signal_group_consistency"].items():
    print(f"  {group}: {value:.2f}%")

print("\nFramework Disclosure:")
for framework, value in summary["framework_disclosure_consistency"].items():
    print(f"  {framework}: {value:.2f}%")

print("\nDisclosure corrections:")
print(f"  Over-rating: {over_rating}")
print(f"  Under-rating: {under_rating}")

print("\nLowest positive-recall signals:")
print(
    signal_df[
        [
            "signal",
            "consistency",
            "positive_precision",
            "positive_recall",
            "positive_f1",
        ]
    ].head(5).to_string(index=False)
)

print(f"\nOutputs: {OUTPUT_DIR}")