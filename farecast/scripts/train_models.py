"""Step 2 of the pipeline: train, compare and evaluate fare models.

1. Chronological split on flight date: train < 15 Mar, validation 15-21 Mar, test >= 22 Mar 2022.
2. Fit every candidate model on train, compare on validation, pick the lowest validation MAE.
3. Refit the chosen model on train + validation and score once on the untouched test set.
4. Quantile models (10th / 90th percentile) fit on train -> 80% ranges, widened by a split-conformal
   margin computed on validation; coverage checked on test.
5. Permutation feature importance on the test set.
6. For contrast, score the chosen model with a *random* split (and compute importance there too).
7. Refit the chosen model and quantile models on all data for use in the app.

Usage:
    python scripts/train_models.py            # full run
    python scripts/train_models.py --quick    # smaller sample, for a fast smoke test
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from farecast import analysis, config, models  # noqa: E402
from farecast.data import load_processed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="train on a 15%% sample (smoke test)")
    args = ap.parse_args()
    t_start = time.perf_counter()

    df = load_processed()
    if args.quick:
        df = df.sample(frac=0.15, random_state=config.RANDOM_STATE).sort_values("flight_date")
    train, valid, test = models.chronological_split(df)
    split = {name: {"rows": int(len(part)), "from": str(part["flight_date"].min().date()),
                    "to": str(part["flight_date"].max().date()),
                    "days_left": [int(part["days_left"].min()), int(part["days_left"].max())]}
             for name, part in (("train", train), ("validation", valid), ("test", test))}
    print("Chronological split:")
    for k, v in split.items():
        print(f"  {k:<11} {v['rows']:>8,} rows  {v['from']} .. {v['to']}  days_left {v['days_left']}")

    print("Model comparison on validation:")
    fits = models.compare_on_validation(train, valid)
    best = min(fits, key=lambda r: r.valid["MAE"])
    print(f"Selected: {best.name}")

    trval = pd.concat([train, valid])

    # Test-set scores for every model (refit on train+valid) so the table is complete.
    test_rows = []
    preds_best = best_refit = None
    for r in fits:
        m = clone(r.model).fit(models.X_of(trval), trval[config.TARGET])
        p = m.predict(models.X_of(test))
        row = {"model": r.name, "fit_seconds": round(r.seconds, 1), "validation": r.valid,
               "test": models.metrics(test[config.TARGET], p),
               "test_by_class": models.metrics_by_class(test, p)}
        test_rows.append(row)
        if r.name == best.name:
            preds_best, best_refit = p, m
        print(f"  test {r.name:<24} MAE={row['test']['MAE']:>8.0f}  RMSE={row['test']['RMSE']:>8.0f}  "
              f"R2={row['test']['R2']:.4f}  MAPE={row['test']['MAPE']:.3f}")

    print("Quantile models (80% interval): fit on train, calibrate on validation, check on test...")
    q_train = {a: m.fit(models.X_of(train), train[config.TARGET])
               for a, m in models.make_quantile_models().items()}
    margin = models.conformal_margin(q_train, models.X_of(valid), valid[config.TARGET])
    cov_raw = models.interval_coverage(q_train, models.X_of(test), test[config.TARGET])
    cov_cal = models.interval_coverage(q_train, models.X_of(test), test[config.TARGET], margin)
    print(f"  raw quantile interval coverage on test:   {cov_raw['empirical']:.3f} (nominal 0.80)")
    print(f"  conformal-calibrated coverage on test:    {cov_cal['empirical']:.3f} (log margin {margin:.3f})")

    print("Permutation importance on chronological test...")
    imp = models.permutation_table(best_refit, models.X_of(test), test[config.TARGET])
    print(imp.to_string(index=False))

    print("Random-split comparison (for contrast only)...")
    rnd, rnd_model, rnd_test = models.random_split_score(best.model, df)
    print(f"  random split MAE={rnd['MAE']:.0f}  R2={rnd['R2']:.4f}")
    rp = rnd_model.predict(models.X_of(rnd_test))
    rwin = rnd_test.assign(window=analysis.booking_window(rnd_test["days_left"]),
                           ae=np.abs(rp - rnd_test["price"]), ape=np.abs(rp - rnd_test["price"]) / rnd_test["price"])
    by_window_rnd = (rwin.groupby("window", observed=True)
                     .agg(n=("price", "size"), MAE=("ae", "mean"), MAPE=("ape", "mean")).reset_index())
    by_window_rnd["window"] = by_window_rnd["window"].astype(str)
    print(by_window_rnd.to_string(index=False))
    imp_rnd = models.permutation_table(rnd_model, models.X_of(rnd_test), rnd_test[config.TARGET])
    print("Permutation importance on random hold-out (all booking windows present):")
    print(imp_rnd.to_string(index=False))

    # Error analysis by route (test)
    err = test.assign(pred=preds_best, abs_err=lambda d: (d["pred"] - d["price"]).abs(),
                      ape=lambda d: (d["pred"] - d["price"]).abs() / d["price"])
    by_route = (err.groupby(["route", "class"], observed=True)
                .agg(n=("price", "size"), MAE=("abs_err", "mean"), MAPE=("ape", "mean"))
                .reset_index().sort_values("MAPE"))
    by_window = (err.groupby("days_left")
                 .agg(MAE=("abs_err", "mean"), MAPE=("ape", "mean")).reset_index())

    print("Refitting selected model + quantile models on all data for the app...")
    final = clone(best.model).fit(models.X_of(df), df[config.TARGET])
    q_final = {a: m.fit(models.X_of(df), df[config.TARGET]) for a, m in models.make_quantile_models().items()}

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"model_name": best.name, "trained_on_rows": int(len(df)), "features": config.FEATURES,
            "trained_at": datetime.now().isoformat(timespec="seconds"), "quick": bool(args.quick),
            "sklearn": sklearn.__version__, "python": platform.python_version()}
    joblib.dump({"model": final, "meta": meta}, config.MODEL_FILE, compress=3)
    joblib.dump({"models": q_final, "margin": margin, "nominal": 0.8}, config.QUANTILE_FILE, compress=3)

    results = {
        "generated_at": meta["trained_at"],
        "quick_run": bool(args.quick),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
        "split": split,
        "selection_rule": "lowest validation MAE",
        "selected_model": best.name,
        "models": test_rows,
        "interval_80": {"raw": cov_raw, "calibrated": cov_cal, "method":
                        "HistGradientBoosting quantile loss (10th/90th pct) on log price, fit on train; "
                        "split-conformal margin from validation; coverage measured on test"},
        "random_split_contrast": rnd,
        "permutation_importance": imp.to_dict("records"),
        "permutation_importance_random_holdout": imp_rnd.to_dict("records"),
        "error_by_route_class": by_route.to_dict("records"),
        "error_by_days_left": by_window.to_dict("records"),
        "error_by_window_random_holdout": by_window_rnd.to_dict("records"),
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }
    config.RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved model -> {config.MODEL_FILE}")
    print(f"Saved evaluation -> {config.RESULTS_JSON}")
    print(f"Done in {results['runtime_seconds']}s")


if __name__ == "__main__":
    main()
