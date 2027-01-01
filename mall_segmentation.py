"""Advanced K-Means customer segmentation and evaluation."""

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
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).parent
OUT = HERE / "outputs" / "mall"

DATA_PATH = HERE / "data" / "Mall_Customers.csv"

K_VALUES = range(2, 11)

N_INIT = 20

RANDOM_SEEDS = [10, 20, 30, 40, 50]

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

    if not df["Gender"].isin(["Male", "Female"]).all():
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
        raise ValueError("CustomerID must be positive.")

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

    return df


def preprocess_features(df):
    """Encode categorical features and scale clustering features."""

    encoded_df = df.copy()

    encoded_df["Gender"] = encoded_df["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    X = encoded_df.drop(columns=["CustomerID"])

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\nFeature encoding completed.")
    print("Feature scaling completed.")
    print("Scaled feature shape:", X_scaled.shape)

    return X_scaled


def evaluate_clusters(X_scaled):
    """Evaluate different cluster counts."""

    results = []

    print("\n========== CLUSTER EVALUATION ==========")

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            random_state=10
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(
                X_scaled, labels
            ),
            "Davies-Bouldin Index": davies_bouldin_score(
                X_scaled, labels
            ),
            "Calinski-Harabasz Score": calinski_harabasz_score(
                X_scaled, labels
            )
        })

    results_df = pd.DataFrame(results)

    print("\nEvaluation comparison:")
    print(results_df.round(3).to_string(index=False))

    results_df.to_csv(
        OUT / "cluster_evaluation.csv",
        index=False
    )

    return results_df


def plot_evaluation(results_df):
    """Generate evaluation graphs."""

    metrics = [
        ("Inertia", "elbow.png", "Elbow Method"),
        (
            "Silhouette Score",
            "silhouette.png",
            "Silhouette Score Analysis"
        ),
        (
            "Davies-Bouldin Index",
            "davies_bouldin.png",
            "Davies-Bouldin Analysis"
        ),
        (
            "Calinski-Harabasz Score",
            "calinski_harabasz.png",
            "Calinski-Harabasz Analysis"
        )
    ]

    for column, filename, title in metrics:

        plt.figure()

        plt.plot(
            results_df["K"],
            results_df[column],
            marker="o"
        )

        plt.xlabel("Number of clusters (K)")
        plt.ylabel(column)
        plt.title(title)

        save(filename)


def evaluate_stability(X_scaled):
    """Check clustering stability across random initializations."""

    stability_results = []

    print("\n========== CLUSTER STABILITY ==========")

    for k in K_VALUES:

        labels_list = []

        for seed in RANDOM_SEEDS:

            model = KMeans(
                n_clusters=k,
                n_init=N_INIT,
                random_state=seed
            )

            labels = model.fit_predict(X_scaled)

            labels_list.append(labels)

        # Compare every pair of clustering results
        ari_scores = []

        for i in range(len(labels_list)):
            for j in range(i + 1, len(labels_list)):

                ari = adjusted_rand_score(
                    labels_list[i],
                    labels_list[j]
                )

                ari_scores.append(ari)

        mean_stability = sum(ari_scores) / len(ari_scores)

        stability_results.append({
            "K": k,
            "Mean Stability (ARI)": mean_stability
        })

        print(
            f"K={k}: Mean Stability = {mean_stability:.4f}"
        )

    stability_df = pd.DataFrame(stability_results)

    stability_df.to_csv(
        OUT / "cluster_stability.csv",
        index=False
    )

    return stability_df


def train_final_model(df, X_scaled, results_df):
    """Train the final K-Means model."""

    best_index = results_df["Silhouette Score"].idxmax()

    best_k = int(results_df.loc[best_index, "K"])

    print(f"\nProvisional K selected: {best_k}")

    model = KMeans(
        n_clusters=best_k,
        n_init=N_INIT,
        random_state=10
    )

    labels = model.fit_predict(X_scaled)

    df = df.copy()
    df["Segment"] = labels

    return df, best_k, model


def analyze_cluster_sizes(df):
    """Analyze customer distribution across segments."""

    cluster_sizes = (
        df["Segment"]
        .value_counts()
        .sort_index()
        .rename("Customers")
        .reset_index()
    )

    cluster_sizes.columns = ["Segment", "Customers"]

    cluster_sizes["Percentage"] = (
        cluster_sizes["Customers"] / len(df) * 100
    ).round(2)

    print("\n========== CLUSTER SIZE ANALYSIS ==========")
    print(cluster_sizes.to_string(index=False))

    cluster_sizes.to_csv(
        OUT / "cluster_sizes.csv",
        index=False
    )

    # Cluster size visualization
    plt.figure()

    sns.barplot(
        data=cluster_sizes,
        x="Segment",
        y="Customers"
    )

    plt.title("Number of Customers in Each Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")

    save("cluster_sizes.png")

    return cluster_sizes


def analyze_individual_silhouette(df, X_scaled):
    """Calculate silhouette scores for individual customers."""

    scores = silhouette_samples(
        X_scaled,
        df["Segment"]
    )

    silhouette_df = pd.DataFrame({
        "CustomerID": df["CustomerID"],
        "Segment": df["Segment"],
        "Silhouette Score": scores
    })

    cluster_scores = (
        silhouette_df
        .groupby("Segment")["Silhouette Score"]
        .agg(["mean", "min", "max"])
        .round(4)
    )

    print("\n========== INDIVIDUAL CLUSTER QUALITY ==========")
    print(cluster_scores)

    silhouette_df.to_csv(
        OUT / "individual_silhouette_scores.csv",
        index=False
    )

    cluster_scores.to_csv(
        OUT / "cluster_silhouette_summary.csv"
    )

    plt.figure()

    sns.boxplot(
        data=silhouette_df,
        x="Segment",
        y="Silhouette Score"
    )

    plt.title("Silhouette Score Distribution by Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Silhouette Score")

    save("cluster_silhouette.png")


def visualize_segments(df, X_scaled, best_k):
    """Visualize segments using PCA."""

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

    # Step 2: Feature encoding and scaling
    X_scaled = preprocess_features(df)

    # Step 3: Evaluate cluster counts
    results_df = evaluate_clusters(X_scaled)

    plot_evaluation(results_df)

    # Step 4: Stability evaluation
    stability_df = evaluate_stability(X_scaled)

    # Train final model provisionally using silhouette
    df, best_k, model = train_final_model(
        df,
        X_scaled,
        results_df
    )

    # Analyze cluster sizes
    analyze_cluster_sizes(df)

    # Analyze individual silhouette scores
    analyze_individual_silhouette(df, X_scaled)

    # Visualize customer segments
    visualize_segments(
        df,
        X_scaled,
        best_k
    )

    # Generate customer profiles
    generate_segment_profile(df)

    print("\n========== FINAL EVALUATION ==========")
    print(f"Provisional number of clusters: {best_k}")

    selected_stability = stability_df.loc[
        stability_df["K"] == best_k,
        "Mean Stability (ARI)"
    ].iloc[0]

    print(f"Mean clustering stability: {selected_stability:.4f}")

    print("\nCustomer segmentation completed successfully.")

    print("\nGenerated evaluation files:")
    print("1. cluster_evaluation.csv")
    print("2. cluster_stability.csv")
    print("3. cluster_sizes.csv")
    print("4. individual_silhouette_scores.csv")
    print("5. cluster_silhouette_summary.csv")

    print("\nGenerated visualization files:")
    print("6. elbow.png")
    print("7. silhouette.png")
    print("8. davies_bouldin.png")
    print("9. calinski_harabasz.png")
    print("10. cluster_sizes.png")
    print("11. cluster_silhouette.png")
    print("12. segments.png")


if __name__ == "__main__":
    main()
