"""Check that pools.py gives the same pool as the k=5 K-Means fit.

Refits the same pipeline (same split and random_state) and compares labels
for every test row. pools.py is the file copied into the app.
"""

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cluster_travelers import FEATURE_COLUMNS, RANDOM_STATE, V1_K, load_and_prepare
from pools import assign_pool

DIET_NAMES = {0: "flexible", 1: "mostly", 2: "strict"}


def main():
    prepared, _, _ = load_and_prepare()
    train_rows, test_rows = train_test_split(
        prepared, test_size=0.30, random_state=RANDOM_STATE
    )
    scaler = StandardScaler().fit(train_rows[FEATURE_COLUMNS])
    model = KMeans(n_clusters=V1_K, n_init=10, random_state=RANDOM_STATE)
    model.fit(scaler.transform(train_rows[FEATURE_COLUMNS]))
    expected = model.predict(scaler.transform(test_rows[FEATURE_COLUMNS]))

    matches = 0
    for row, label in zip(test_rows[FEATURE_COLUMNS].to_dict("records"), expected):
        row["diet_strictness"] = DIET_NAMES[int(row["diet_strictness"])]
        matches += assign_pool(row)["pool"] == label
    print(f"pools.py matches K-Means on {matches} of {len(expected)} test rows")


if __name__ == "__main__":
    main()
