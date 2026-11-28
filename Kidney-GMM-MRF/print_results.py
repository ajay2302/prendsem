"""
print_results.py  —  Print Dataset 4 testing summary, QC stats, and partial-arc metrics.
"""
import os
import json
import pandas as pd

OUT_TEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "testing_kidney_dataset_4")
SUMMARY_PATH = os.path.join(OUT_TEST, "testing_summary.json")
METRICS_CSV = os.path.join(OUT_TEST, "quality_reports", "partial_boundary_metrics.csv")
OLD_NEW_CSV = os.path.join(OUT_TEST, "quality_reports", "old_vs_corrected_comparison.csv")

if not os.path.isfile(SUMMARY_PATH):
    print(f"Missing {SUMMARY_PATH}. Run test.py first.")
    raise SystemExit(1)

with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
    summary = json.load(f)

print("=" * 68)
print("  DATASET 4 TESTING SUMMARY")
print("=" * 68)
print(f"  Discovered / Processed : {summary['discovered_frames']} / {summary['processed_successfully']}")
print(f"  Failed frames          : {len(summary['failed_frames'])}")
print(f"  Total duration         : {summary['total_duration_sec']}s")
print(f"  QC summary             : {summary['qc_summary']}")
print(f"  MRF stage comparison   : {summary['mrf_stage_summary']}")
print(f"  Partial-arc evaluation : {summary['partial_boundary_evaluation']}")

if os.path.isfile(METRICS_CSV):
    df = pd.read_csv(METRICS_CSV)
    print("\n=== TOP 10 (Partial-Arc F1) ===")
    print(df.head(10)[["name", "f1", "precision", "recall", "error_pct", "pred_px", "gt_px"]].to_string(index=False))
    print("\n=== BOTTOM 10 (Partial-Arc F1) ===")
    print(df.tail(10)[["name", "f1", "precision", "recall", "error_pct", "pred_px", "gt_px"]].to_string(index=False))

if os.path.isfile(OLD_NEW_CSV):
    odf = pd.read_csv(OLD_NEW_CSV)
    print("\n=== OLD vs CORRECTED (Representative Frames) ===")
    print(odf.to_string(index=False))
