from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
OUTPUT_DIR = Path("outputs")
FEATURES = [
    "annual_spend",
    "orders_last_year",
    "average_basket_value",
    "days_since_last_order",
]


def describe_segment(profile: pd.Series, spend_median: float) -> str:
    spend = profile["annual_spend"]
    recency = profile["days_since_last_order"]
    frequency = profile["orders_last_year"]
    if spend >= spend_median and recency >= 60:
        return "Higher-spend, lapsing"
    if spend >= spend_median and frequency >= 30:
        return "High-value, active"
    if recency >= 60:
        return "Low-activity, lapsed"
    return "Regular, active"


def main() -> None:
    customers = pd.read_csv(DATA_PATH)
    missing = sorted(set(["customer_id", *FEATURES]) - set(customers.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    for column in FEATURES:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(subset=["customer_id", *FEATURES]).copy()
    customers = customers.drop_duplicates("customer_id", keep="last")
    if len(customers) < 5:
        raise ValueError("At least five valid customers are needed for this example.")

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(customers[FEATURES])
    model = KMeans(n_clusters=4, n_init=20, random_state=42)
    customers["cluster"] = model.fit_predict(scaled_features)

    profile = (
        customers.groupby("cluster")[FEATURES]
        .mean()
        .round(2)
        .sort_values("annual_spend")
    )
    spend_median = float(np.median(customers["annual_spend"]))
    names = {
        int(cluster): describe_segment(row, spend_median)
        for cluster, row in profile.iterrows()
    }
    customers["segment"] = customers["cluster"].map(names)

    score = silhouette_score(scaled_features, customers["cluster"])
    profile = profile.reset_index()
    profile["segment"] = profile["cluster"].map(names)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    customers.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
    profile.to_csv(OUTPUT_DIR / "segment_profiles.csv", index=False)

    print(f"Customers assigned: {len(customers)}")
    print(f"Silhouette score: {score:.3f}")
    print("Segment profiles:")
    print(profile.to_string(index=False))
    print(f"Reports written to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
