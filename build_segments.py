
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path
Path("outputs").mkdir(exist_ok=True)

subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Subscriber rows:", len(subscribers))
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features].copy()

print("\nMissing values:")
print(X.isnull().sum())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nScaled data shape:", X_scaled.shape)

results = []
for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

results_df = pd.DataFrame(results)

print("\nK-MEANS RESULTS")
print(results_df.round(3).to_string(index=False))
results_df.to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)
print("\nResults saved to outputs/kmeans_evaluation.csv")

final_kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["cluster"] = final_kmeans.fit_predict(X_scaled)


subscribers[["subscriber_id", "cluster"]].to_csv(
    "outputs/subscriber_segments.csv",
    index=False
)

subscribers["cluster"] = final_kmeans.predict(X_scaled)

cluster_profiles = subscribers.groupby("cluster").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_hours_watched=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(2)

cluster_profiles["churn_rate"] = (
    cluster_profiles["churn_rate"] * 100
).round(2)

print("\nFINAL CLUSTER PROFILES")
print(cluster_profiles.to_string())

segment_names = {
    0: "Low-Engagement",
    1: "Established-Regular",
    2: "Premium",
    3: "At-Risk"
}

cluster_profiles["segment_name"] = pd.Series(segment_names)

print("\nNAMED SEGMENTS")
print(cluster_profiles.to_string())

highest_churn_cluster = cluster_profiles["churn_rate"].idxmax()

print("\nHighest churn cluster:", highest_churn_cluster)
print("Highest churn rate:",
      cluster_profiles.loc[highest_churn_cluster, "churn_rate"], "%")

highest_recharge_cluster = cluster_profiles[
    "avg_monthly_recharge"
].idxmax()

print("\nPremium cluster:", highest_recharge_cluster)

cluster_profiles.to_csv("outputs/cluster_profiles.csv")

subscribers["segment_id"] = subscribers["cluster"]
subscribers["segment_name"] = subscribers["cluster"].map(segment_names)

segments = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv("outputs/segments.csv", index=False)

print("\nSaved outputs/segments.csv")
print("Number of subscribers:", len(segments))
print("Unique subscriber IDs:", segments["subscriber_id"].nunique())

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

new_subscriber_scaled = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    final_kmeans.cluster_centers_ - new_subscriber_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER DISTANCES")

for cluster_id, distance in enumerate(distances):
    print(
        "Cluster", cluster_id,
        segment_names[cluster_id],
        "Distance:", round(distance, 4)
    )

nearest_cluster = int(np.argmin(distances))
nearest_segment = segment_names[nearest_cluster]

print("\nNearest cluster:", nearest_cluster)
print("Nearest segment:", nearest_segment)
print("Nearest distance:", round(distances[nearest_cluster], 4))

predicted_cluster = int(final_kmeans.predict(new_subscriber_scaled)[0])

print("K-means predicted cluster:", predicted_cluster)

if nearest_cluster == predicted_cluster:
    print("SUCCESS: Hand calculation agrees with kmeans.predict()")
else:
    print("ERROR: The two cluster assignments do not match")

print("\nFINAL CLUSTER PROFILES")
print(cluster_profiles.to_string())

cluster_profiles.to_csv("outputs/cluster_profiles.csv")

print("\nCluster files saved successfully.")
