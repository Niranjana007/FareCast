"""Step 1 of the pipeline: raw CSV -> cleaned, validated Parquet + data-quality report.

Usage:
    python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from farecast import config  # noqa: E402
from farecast.data import clean, compare_with_published_clean, load_raw  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    print(f"Reading raw files from {config.DATA_RAW}")
    raw = load_raw()
    print(f"  raw rows: {len(raw):,}")
    df, report = clean(raw)
    for s in report.steps:
        print(f"  {s['step']:<48} {s['rows_before']:>8,} -> {s['rows_after']:>8,}  (-{s['removed']:,})")

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.FLIGHTS_PARQUET, index=False)

    quality = report.to_dict()
    quality["cross_check_published_clean"] = compare_with_published_clean(
        df, config.DATA_RAW / "Clean_Dataset.csv")
    quality["source"] = {
        "name": "Flight Price Prediction (EaseMyTrip, India)",
        "files": ["economy.csv", "business.csv", "Clean_Dataset.csv"],
        "obtained": "Kaggle archive downloaded by the project owner (archive.zip)",
        "collection_period": f"{quality['checks']['flight_date_min']} to {quality['checks']['flight_date_max']}",
    }
    config.QUALITY_JSON.write_text(json.dumps(quality, indent=2, default=str), encoding="utf-8")
    print(f"Saved {len(df):,} rows -> {config.FLIGHTS_PARQUET}")
    print(f"Saved data-quality report -> {config.QUALITY_JSON}")
    cc = quality["cross_check_published_clean"]
    if cc.get("available"):
        print(f"  cross-check vs Clean_Dataset.csv: {cc['our_rows']:,} vs {cc['published_rows']:,} rows; "
              f"days_left counts match exactly for {cc['days_left_values_matching_exactly']}/"
              f"{cc['days_left_values_total']} values (max diff {cc['days_left_max_abs_count_diff']})")
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
