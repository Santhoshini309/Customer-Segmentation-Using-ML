"""K-Means segmentation of mall customers."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).parent
OUT = HERE / "outputs" / "mall"

DATA_PATH = HERE / "data" / "Mall_Customers.csv"

K_VALUES = range(2, 11)

REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def load_and_clean_data():
    """Load and validate the customer dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("\nOriginal dataset shape:", df.shape)

    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        print(f"Removing {duplicate_count} duplicate records.")
        df = df.drop_duplicates()

    # Clean Gender
    df["Gender"] = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    valid_genders = ["Male", "Female"]

    if not df["Gender"].isin(valid_genders).all():
        raise ValueError("Unexpected Gender values found.")

    # Convert numeric columns
    numeric_columns = [
        "CustomerID",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove missing values
    missing_count = df.isnull().sum().sum()

    if missing_count > 0:
        print(f"Removing {missing_count} missing values.")
        df = df.dropna()

    # Validate CustomerID
    if (df["CustomerID"] <= 0).any():
        raise ValueError("CustomerID must contain positive values.")

    if (df["CustomerID"] % 1 != 0).any():
        raise ValueError("CustomerID must contain integer values.")

    if df["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID values found.")

    df["CustomerID"] = df["CustomerID"].astype(int)

    # Validate Age
    if ((df["Age"] <= 0) | (df["Age"] > 120)).any():
        raise ValueError("Invalid Age values found.")

    # Validate Income
    if (df["Annual Income (k$)"] < 0).any():
        raise ValueError("Annual Income cannot be negative.")

    # Validate Spending Score
    if (
        (df["Spending Score (1-100)"] < 1)
        | (df["Spending Score (1-100)"] > 100)
    ).any():
        raise ValueError("Invalid Spending Score values found.")

    print("\nData cleaning completed.")
    print("Final dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDataset information:")
    df.info()

    return df


def preprocess_features(df):
    """Encode categorical features and scale clustering features."""

    df["Gender"] = df["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    X = df.drop(columns=["CustomerID"])

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\nFeature encoding completed.")
    print("Feature scaling completed.")
    print("Scaled feature shape:", X_scaled.shape)

    return X_scaled


def evaluate_clusters(X_scaled):
    """Evaluate different cluster counts using four metrics."""

    results = []

    print("\n========== CLUSTER EVALUATION ==========")

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=10
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_

        silhouette = silhouette_score(X_scaled, labels)

        davies_bouldin = davies_bouldin_score(
            X_scaled, labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X_scaled, labels
        )

        results.append({
            "K": k,
            "Inertia": inertia,
            "Silhouette Score": silhouette,
            "Davies-Bouldin Index": davies_bouldin,
            "Calinski-Harabasz Score": calinski_harabasz
        })

        print(f"\nK = {k}")
        print(f"Inertia: {inertia:.3f}")
        print(f"Silhouette Score: {silhouette:.3f}")
        print(f"Davies-Bouldin Index: {davies_bouldin:.3f}")
        print(f"Calinski-Harabasz Score: {calinski_harabasz:.3f}")

    results_df = pd.DataFrame(results)

    print("\n========== COMPARISON TABLE ==========")
    print(results_df.round(3).to_string(index=False))

    # Save evaluation results
    results_df.to_csv(
        OUT / "cluster_evaluation.csv",
        index=False
    )

    return results_df


def plot_evaluation(results_df):
    """Generate evaluation metric visualizations."""

    # 1. Elbow Method
    plt.figure()

    plt.plot(
        results_df["K"],
        results_df["Inertia"],
        marker="o"
    )

    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")

    save("elbow.png")

    # 2. Silhouette Score
    plt.figure()

    plt.plot(
        results_df["K"],
        results_df["Silhouette Score"],
        marker="o"
    )

    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score Analysis")

    save("silhouette.png")

    # 3. Davies-Bouldin Index
    plt.figure()

    plt.plot(
        results_df["K"],
        results_df["Davies-Bouldin Index"],
        marker="o"
    )

    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Davies-Bouldin Index")
    plt.title("Davies-Bouldin Index Analysis")

    save("davies_bouldin.png")

    # 4. Calinski-Harabasz Score
    plt.figure()

    plt.plot(
        results_df["K"],
        results_df["Calinski-Harabasz Score"],
        marker="o"
    )

    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Calinski-Harabasz Score")
    plt.title("Calinski-Harabasz Score Analysis")

    save("calinski_harabasz.png")


def train_final_model(df, X_scaled, results_df):
    """Train final K-Means model using the best silhouette score."""

    best_index = results_df["Silhouette Score"].idxmax()

    best_k = int(results_df.loc[best_index, "K"])

    print(f"\nSelected K based on silhouette score: {best_k}")

    model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=10
    )

    df["Segment"] = model.fit_predict(X_scaled)

    return df, best_k


def visualize_segments(df, X_scaled, best_k):
    """Visualize customer segments using PCA."""

    points = PCA(
        n_components=2,
        random_state=10
    ).fit_transform(X_scaled)

    plt.figure()

    sns.scatterplot(
        x=points[:, 0],
        y=points[:, 1],
        hue=df["Segment"],
        palette="bright"
    )

    plt.title(
        f"Customer Segments (K={best_k}, PCA Visualization)"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    save("segments.png")


def generate_segment_profile(df):
    """Generate customer segment profiles."""

    profile = (
        df.drop(columns=["CustomerID"])
        .groupby("Segment")
        .mean()
        .round(2)
    )

    profile["Customers"] = df["Segment"].value_counts()

    print("\n========== CUSTOMER SEGMENT PROFILE ==========")
    print(profile)

    profile.to_csv(
        OUT / "segment_profile.csv"
    )

    df.to_csv(
        OUT / "customers_with_segments.csv",
        index=False
    )


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1: Data cleaning
    df = load_and_clean_data()

    print("\nStatistical Summary:")
    print(df.describe())

    # Original visualizations
    sns.countplot(x="Gender", data=df)
    save("gender.png")

    for col, name in [
        ("Age", "age"),
        ("Annual Income (k$)", "income"),
        ("Spending Score (1-100)", "score")
    ]:
        sns.histplot(df[col], kde=True)
        save(f"{name}.png")

    # Step 2: Feature encoding and scaling
    X_scaled = preprocess_features(df)

    # Step 3: Evaluate different cluster counts
    results_df = evaluate_clusters(X_scaled)

    # Generate evaluation graphs
    plot_evaluation(results_df)

    # Train final model
    df, best_k = train_final_model(
        df,
        X_scaled,
        results_df
    )

    # Visualize customer segments
    visualize_segments(
        df,
        X_scaled,
        best_k
    )

    # Generate customer profiles
    generate_segment_profile(df)

    print("\nCustomer segmentation completed successfully.")

    print("\nGenerated evaluation files:")
    print("1. cluster_evaluation.csv")
    print("2. elbow.png")
    print("3. silhouette.png")
    print("4. davies_bouldin.png")
    print("5. calinski_harabasz.png")
    print("6. segments.png")
    print("7. segment_profile.csv")
    print("8. customers_with_segments.csv")


if __name__ == "__main__":
    main()
