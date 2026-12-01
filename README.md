# AiProjectTeam – v1 model (traveler pools)

K-Means (k=5) that puts travelers into 5 "pools". Travelers are seated only
with people in the same pool, at tables of 5, balancing gender within the pool.
This cuts the share of tables with a lifestyle clash from 81.6% (random
seating) to 39.0% on the test set.

This repo holds all fitting and evaluation code. The app
([AiProjectTeam-](https://github.com/Krish102305/AiProjectTeam-)) holds only
the exported parameters and the decision logic.

## Features

| Feature | Values |
|---|---|
| age | years (18–70 in the data) |
| drinks | 0 – 5 (higher = drinks more) |
| smokes | 0 – 2 (higher = smokes more) |
| education_level | 1 – 5 |
| diet_strictness | flexible / unknown = 0, mostly = 1, strict = 2 |

`sex` is kept for gender balancing but is not a clustering feature.
Missing drinks / smokes / education_level are filled with the median.
Features are standardized (StandardScaler fit on the 70% train split).

## Files

- `data/profiles_revised.csv.zip`: raw profiles
- `data/profiles_clean.csv`: prepared profiles used by the model
- `models/cluster_travelers.py`: data prep, elbow (k=1–10, train vs test),
  k=5 fit, pool profiles, clash-rate evaluation, revenue estimate
- `models/export_params.py`: refits the same k=5 model and prints the
  parameters the app needs (centroids, scaler, medians, pool averages)
- `models/pools.py`: the packaged model copied into the app (plain numbers +
  `assign_pool`, no imports)
- `models/check_pools.py`: checks `pools.py` gives the same pool as K-Means
- `models/INTEGRATION.md`: instructions for adding `pools.py` to the app
- `models/charts/`: elbow and clash-rate charts

## Run

```bash
pip install -r requirements.txt
cd models
python cluster_travelers.py   # fit + evaluate, writes charts/
python export_params.py       # print parameters for the app
python check_pools.py         # pools.py vs K-Means: 17953 of 17953 match
```
