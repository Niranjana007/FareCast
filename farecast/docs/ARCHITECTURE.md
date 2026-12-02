# FareCast architecture

The PDF (`FareCast_Technical_Documentation.pdf`, Section 5) has the drawn diagrams. This is the text version.

## Layers

```
DATA SOURCES      data/raw/economy.csv, business.csv (raw, with flight date)
                  data/raw/Clean_Dataset.csv (publisher copy, cross-check only)
        │
BATCH PIPELINE    scripts/prepare_data.py  ──►  scripts/train_models.py
        │                 │                              │
ARTEFACTS         flights.parquet, data_quality.json     fare_model.joblib, fare_quantiles.joblib, results.json
        │
CORE LIBRARY      farecast/config.py · data.py · analysis.py · insights.py · anomalies.py · models.py
        │
PRESENTATION      app.py + app_pages/*.py  (Streamlit)  ·  farecast/ui/ (state cache, charts, components, theme)
        │
USER              browser → http://localhost:8502
```

## Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Paths, snapshot date (10 Feb 2022), split dates, feature lists, category orders |
| `data.py` | Load raw CSVs, parse price/duration/stops/times, drop bad rows, validate, cross-check |
| `analysis.py` | Group summaries, booking curve, booking windows, weekly decomposition, comparable fares, percentiles |
| `insights.py` | Rule-based insight engine; fare check verdicts |
| `anomalies.py` | Peer-group extreme-outlier fences (Tukey 3×IQR on log fare) and Isolation Forest |
| `models.py` | Baseline + Linear / RF / HGB (+ optional XGBoost), chronological split, metrics, quantile models, conformal margin, permutation importance, prediction helpers |
| `ui/state.py` | `st.cache_data` / `st.cache_resource` loaders and "not set up yet" guards |
| `ui/charts.py`, `ui/components.py`, `ui/theme.py` | Plotly styling, cards and pickers, sky theme and SVG artwork |

## Design choices

- **No UI code in the core package**, so everything is unit-testable and reusable from scripts.
- **Parquet + JSON + joblib** instead of a database: the dataset is static and read-only.
- **Offline by design:** no network calls; Streamlit usage statistics disabled in `.streamlit/config.toml`.
- **Every reported number is generated** (results.json, data_quality.json), never typed by hand.
