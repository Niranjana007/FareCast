# FareCast method summary

## Data preparation (scripts/prepare_data.py)

1. Load `economy.csv` + `business.csv` and add a `class` column (300,261 rows).
2. Parse flight date and price (`"5,953"` → 5953).
3. Parse duration (`"02h 10m"` → 2.17 h); 4 malformed values such as `"1.03h m"` removed.
4. Normalise stops (non-stop / 1 stop / 2+ stops), keeping layover text separately.
5. Parse departure/arrival times and map them to six 4-hour slots.
6. Drop airlines with fewer than 100 rows (StarAir 61, Trujet 41).
7. Remove 2 exact duplicates. Result: **300,153 rows**, identical in count to the publisher's clean file.
8. Derive `days_left = flight_date − 2022-02-10` (verified to match the publisher's column exactly).

## Modelling (scripts/train_models.py)

- Target: log(price) via `TransformedTargetRegressor`.
- Features: airline, source, destination, class, stops, departure slot, arrival slot, duration, days_left.
- Chronological split on flight date; selection by validation MAE; single scoring on test.
- 80% range: quantile gradient boosting (10th/90th percentiles) + split-conformal margin from validation.
- Permutation importance on the chronological test and on a random hold-out.

## Analytics

- Booking curve (median + IQR by days_left), weekly decomposition (7-day trend + weekday pattern).
- Insight engine with ≥30 observations per compared group.
- Fare check: percentile among comparable fares, progressively relaxing the match until ≥30 rows.
- Anomalies: peer-group Tukey extreme fences on log fare + Isolation Forest. The first design (median/MAD
  z-scores) flagged about 7% of fares because bucket pricing collapses the MAD; IQR fences flag 2.75%.

## Limitations

Historical (Feb–Mar 2022) single-snapshot data; booking-window and calendar effects are confounded;
test metrics cover flights 40–49 days out; no seat inventory, demand or promotion data.
