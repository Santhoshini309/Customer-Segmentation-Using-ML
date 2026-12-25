"""K-Means segmentation of mall customers (from Customer_Segmentation.ipynb)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

HERE = Path(__file__).parent
OUT = HERE / "outputs" / "mall"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(HERE / "data" / "Mall_Customers.csv")
    print(df.describe())

    sns.countplot(x="Gender", data=df); save("gender.png")
    for col, name in [("Age", "age"), ("Annual Income (k$)", "income"), ("Spending Score (1-100)", "score")]:
        sns.histplot(df[col], kde=True); save(f"{name}.png")

    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    X = df.drop(columns=["CustomerID"])

    scores = {}
    for k in range(2, 11):
        labels = KMeans(n_clusters=k, n_init=10, random_state=10).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
        print(f"k={k}: silhouette={scores[k]:.3f}")
    plt.plot(list(scores), list(scores.values()), "-o")
    plt.xlabel("Number of clusters k"); plt.ylabel("Average silhouette"); save("silhouette.png")

    best_k = max(scores, key=scores.get)
    df["Segment"] = KMeans(n_clusters=best_k, n_init=10, random_state=10).fit_predict(X)

    points = PCA(n_components=2, random_state=10).fit_transform(X)
    sns.scatterplot(x=points[:, 0], y=points[:, 1], hue=df["Segment"], palette="bright")
    plt.title(f"Customer segments (k={best_k}, shown with PCA)"); save("segments.png")

    profile = df.drop(columns=["CustomerID"]).groupby("Segment").mean().round(2)
    profile["Customers"] = df["Segment"].value_counts()
    print(profile)
    profile.to_csv(OUT / "segment_profile.csv")
    df.to_csv(OUT / "customers_with_segments.csv", index=False)


if __name__ == "__main__":
    main()
