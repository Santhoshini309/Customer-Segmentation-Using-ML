"""RFM scoring + K-Means on online retail data (from the Loyal Customers notebook)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
OUT = HERE / "outputs" / "rfm"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(HERE / "data" / "RetailData.csv", encoding="unicode_escape")
    data = data[(data["Country"] == "United Kingdom") & data["CustomerID"].notna() & (data["Quantity"] > 0)].copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
    data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]

    latest = data["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    # Frequency counts purchased lines, as in your notebook. Use "nunique" to count orders instead.
    rfm = data.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda d: (latest - d.max()).days),
        Frequency=("InvoiceNo", "count"),
        Monetary=("TotalAmount", "sum"))

    q = rfm.quantile([0.25, 0.5, 0.75])
    rfm["R"] = 1 + sum((rfm["Recency"] > q.loc[p, "Recency"]).astype(int) for p in q.index)
    for col, key in [("Frequency", "F"), ("Monetary", "M")]:
        rfm[key] = 4 - sum((rfm[col] > q.loc[p, col]).astype(int) for p in q.index)
    rfm["RFMGroup"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    rfm["RFMScore"] = rfm[["R", "F", "M"]].sum(axis=1)
    rfm["Loyalty"] = pd.qcut(rfm["RFMScore"], 4, labels=["Platinum", "Gold", "Silver", "Bronze"])

    logs = np.log(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=1))
    scaled = StandardScaler().fit_transform(logs)

    inertia = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled).inertia_ for k in range(1, 15)]
    plt.plot(range(1, 15), inertia, "-o"); plt.xlabel("k"); plt.ylabel("Sum of squared distances"); save("elbow.png")

    rfm["Cluster"] = KMeans(n_clusters=3, n_init=10, max_iter=1000, random_state=42).fit_predict(scaled)
    for x, y in [("Recency", "Frequency"), ("Frequency", "Monetary"), ("Recency", "Monetary")]:
        plt.scatter(rfm[x], rfm[y], c=rfm["Cluster"], cmap="brg", s=8)
        plt.xlabel(x); plt.ylabel(y); save(f"{x.lower()}_{y.lower()}.png")

    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(1)
    profile["Customers"] = rfm["Cluster"].value_counts()
    print(profile)
    print(rfm["Loyalty"].value_counts())
    rfm.to_csv(OUT / "rfm_scores.csv")


if __name__ == "__main__":
    main()
