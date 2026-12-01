"""Fit the v1 pipeline and print its parameters as plain Python.

Paste the output into the app's model/pools.py. Uses the same data prep,
split, scaler and random_state as cluster_travelers.py, so the numbers match.
"""

from pprint import pformat

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cluster_travelers import (
    DATA_PATH,
    DIET_STRICTNESS,
    FEATURE_COLUMNS,
    IMPUTE_COLUMNS,
    RANDOM_STATE,
    V1_K,
    load_and_prepare,
)


def rounded(values, digits=6):
    return [round(float(v), digits) for v in values]


def main():
    prepared, _, _ = load_and_prepare()
    raw = pd.read_csv(DATA_PATH)
    medians = {c: float(raw[c].median()) for c in IMPUTE_COLUMNS}

    train_rows, _ = train_test_split(
        prepared, test_size=0.30, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_rows[FEATURE_COLUMNS])

    model = KMeans(n_clusters=V1_K, n_init=10, random_state=RANDOM_STATE)
    model.fit(X_train)

    averages = (
        train_rows.assign(pool=model.labels_)
        .groupby("pool")[FEATURE_COLUMNS]
        .mean()
    )

    params = {
        "FEATURES": FEATURE_COLUMNS,
        "DIET_STRICTNESS": DIET_STRICTNESS,
        "MEDIAN_FILLS": medians,
        "SCALER_MEAN": rounded(scaler.mean_),
        "SCALER_SCALE": rounded(scaler.scale_),
        "CENTROIDS": [rounded(row) for row in model.cluster_centers_],
        "POOL_AVERAGES": [rounded(averages.loc[p], 4) for p in range(V1_K)],
    }
    for name, value in params.items():
        print(f"{name} = {pformat(value, width=88, sort_dicts=False)}\n")


if __name__ == "__main__":
    main()
