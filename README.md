# Customer Segmentation

A small unsupervised-learning project that groups fictional customers by annual spend, order frequency, basket size, and recency. It demonstrates feature preparation, standardization, K-means clustering, silhouette scoring, and interpretable cluster summaries.

## Data

`data/customers.csv` contains a compact synthetic sample with no real customer information or identifiers. The four behavioural measures are illustrative and created for this exercise.

## Run

Requires Python 3.10+.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/segment_customers.py
```

The script writes `outputs/customer_segments.csv` and `outputs/segment_profiles.csv`. The silhouette score is a diagnostic of cluster separation on this sample, not proof that these groups are useful in a real business.

## Method

1. Validate required columns and convert behavioural measures to numeric values.
2. Standardize features so spend, frequency, basket value, and recency can contribute on comparable scales.
3. Fit K-means with a fixed seed and four clusters for reproducibility.
4. Report a silhouette score and cluster-level averages.
5. Add descriptive segment names as a convenience; review them before using any segmentation operationally.

## Structure

- `data/customers.csv` — fictional customer behaviour
- `src/segment_customers.py` — data preparation and clustering
- `outputs/` — generated segment assignments and profiles (ignored by Git)

This is a portfolio demonstration, not a targeting or customer eligibility system.