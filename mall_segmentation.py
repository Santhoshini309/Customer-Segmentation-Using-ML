"""Complete Customer Segmentation Project using K-Means."""

from pathlib import Path
from itertools import combinations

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


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "mall"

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


# =========================================================
# HELPER FUNCTION
# =========================================================

def save_plot(filename):
    """Save and close the current visualization."""

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


# =========================================================
# 1. DATA LOADING AND VALIDATION
# =========================================================

def load_and_clean_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== DATA LOADING ==========")

    print("Original dataset shape:", df.shape)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    duplicate_count = df.duplicated().sum()

    if duplicate_count:
        print("Removing duplicate records:", duplicate_count)
        df = df.drop_duplicates()

    df["Gender"] = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    if not df["Gender"].isin(["Male", "Female"]).all():
        raise ValueError("Invalid Gender values found.")

    numeric_columns = [
        "CustomerID",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    missing_count = df.isnull().sum().sum()

    if missing_count:
        print("Removing missing values:", missing_count)
        df = df.dropna()

    if df.empty:
        raise ValueError("Dataset is empty after cleaning.")

    if df["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID values found.")

    if (df["CustomerID"] <= 0).any():
        raise ValueError("CustomerID must be positive.")

    if (df["CustomerID"] % 1 != 0).any():
        raise ValueError("CustomerID must contain integers.")

    df["CustomerID"] = df["CustomerID"].astype(int)

    if ((df["Age"] <= 0) | (df["Age"] > 120)).any():
        raise ValueError("Invalid Age values.")

    if (df["Annual Income (k$)"] < 0).any():
        raise ValueError("Annual Income cannot be negative.")

    if (
        (df["Spending Score (1-100)"] < 1)
        | (df["Spending Score (1-100)"] > 100)
    ).any():
        raise ValueError("Invalid Spending Score values.")

    if len(df) < max(K_VALUES) + 1:
        raise ValueError("Not enough customers for cluster evaluation.")

    print("\nData cleaning completed.")
    print("Final dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    return df


# =========================================================
# 2. FEATURE ENCODING AND SCALING
# =========================================================

def preprocess_features(df):

    encoded_df = df.copy()

    encoded_df["Gender"] = encoded_df["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    feature_columns = [
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    X = encoded_df[feature_columns]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\n========== PREPROCESSING ==========")

    print("Gender encoding completed.")
    print("Feature scaling completed.")
    print("Scaled feature shape:", X_scaled.shape)

    return X_scaled


# =========================================================
# 3. CLUSTER EVALUATION
# =========================================================

def evaluate_clusters(X_scaled):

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

    print(results_df.round(3).to_string(index=False))

    results_df.to_csv(
        OUTPUT_DIR / "cluster_evaluation.csv",
        index=False
    )

    return results_df


def plot_evaluation(results_df):

    metrics = [
        ("Inertia", "elbow.png"),
        ("Silhouette Score", "silhouette.png"),
        ("Davies-Bouldin Index", "davies_bouldin.png"),
        ("Calinski-Harabasz Score", "calinski_harabasz.png")
    ]

    for column, filename in metrics:

        plt.figure(figsize=(8, 5))

        plt.plot(
            results_df["K"],
            results_df[column],
            marker="o"
        )

        plt.xlabel("Number of Clusters (K)")
        plt.ylabel(column)
        plt.title(column + " Analysis")
        plt.xticks(list(K_VALUES))

        save_plot(filename)


# =========================================================
# 4. CLUSTER STABILITY ANALYSIS
# =========================================================

def evaluate_stability(X_scaled):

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

        ari_scores = []

        for labels_a, labels_b in combinations(labels_list, 2):

            ari = adjusted_rand_score(
                labels_a,
                labels_b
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
        OUTPUT_DIR / "cluster_stability.csv",
        index=False
    )

    return stability_df


# =========================================================
# 5. FINAL K-MEANS MODEL
# =========================================================

def train_final_model(df, X_scaled, results_df):

    best_index = results_df["Silhouette Score"].idxmax()

    best_k = int(results_df.loc[best_index, "K"])

    print("\nProvisional K selected:", best_k)

    model = KMeans(
        n_clusters=best_k,
        n_init=N_INIT,
        random_state=10
    )

    labels = model.fit_predict(X_scaled)

    df = df.copy()

    df["Segment"] = labels

    return df, best_k


# =========================================================
# 6. CLUSTER SIZE ANALYSIS
# =========================================================

def analyze_cluster_sizes(df):

    cluster_sizes = (
        df["Segment"]
        .value_counts()
        .sort_index()
        .rename("Customers")
        .reset_index()
    )

    cluster_sizes.columns = [
        "Segment",
        "Customers"
    ]

    cluster_sizes["Percentage"] = (
        cluster_sizes["Customers"] / len(df) * 100
    ).round(2)

    print("\n========== CLUSTER SIZE ANALYSIS ==========")

    print(cluster_sizes.to_string(index=False))

    cluster_sizes.to_csv(
        OUTPUT_DIR / "cluster_sizes.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=cluster_sizes,
        x="Segment",
        y="Customers"
    )

    plt.title("Customer Distribution Across Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")

    save_plot("cluster_sizes.png")


# =========================================================
# 7. INDIVIDUAL SILHOUETTE ANALYSIS
# =========================================================

def analyze_individual_silhouette(df, X_scaled):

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
        OUTPUT_DIR / "individual_silhouette_scores.csv",
        index=False
    )

    cluster_scores.to_csv(
        OUTPUT_DIR / "cluster_silhouette_summary.csv"
    )

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=silhouette_df,
        x="Segment",
        y="Silhouette Score"
    )

    plt.title("Silhouette Score Distribution by Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Silhouette Score")

    save_plot("cluster_silhouette.png")


# =========================================================
# 8. CUSTOMER SEGMENT NAMING AND PROFILING
# =========================================================

def assign_segment_names(df):

    profile = (
        df.groupby("Segment")
        .agg(
            Average_Age=("Age", "mean"),
            Average_Income=("Annual Income (k$)", "mean"),
            Average_Spending=("Spending Score (1-100)", "mean"),
            Customers=("CustomerID", "count")
        )
    )

    income_median = profile["Average_Income"].median()

    spending_median = profile["Average_Spending"].median()

    age_median = profile["Average_Age"].median()

    segment_names = {}

    for segment, row in profile.iterrows():

        age_label = (
            "Younger"
            if row["Average_Age"] <= age_median
            else "Older"
        )

        income_label = (
            "High Income"
            if row["Average_Income"] >= income_median
            else "Low Income"
        )

        spending_label = (
            "High Spenders"
            if row["Average_Spending"] >= spending_median
            else "Low Spenders"
        )

        segment_names[segment] = (
            f"{age_label} {income_label} {spending_label}"
        )

    df["Segment Name"] = df["Segment"].map(segment_names)

    print("\n========== CUSTOMER SEGMENT NAMES ==========")

    for segment, name in segment_names.items():
        print(f"Segment {segment}: {name}")

    df.to_csv(
        OUTPUT_DIR / "customers_with_segments.csv",
        index=False
    )

    return df, profile


# =========================================================
# 9. GENDER DISTRIBUTION
# =========================================================

def analyze_gender_distribution(df):

    gender_data = (
        df.groupby(["Segment Name", "Gender"])
        .size()
        .reset_index(name="Customers")
    )

    gender_pivot = gender_data.pivot(
        index="Segment Name",
        columns="Gender",
        values="Customers"
    ).fillna(0)

    print("\n========== GENDER DISTRIBUTION ==========")

    print(gender_pivot)

    gender_data.to_csv(
        OUTPUT_DIR / "gender_distribution.csv",
        index=False
    )

    gender_pivot.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 6)
    )

    plt.title("Gender Distribution Across Customer Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=45, ha="right")

    save_plot("gender_distribution.png")


# =========================================================
# 10. CUSTOMER PROFILE COMPARISON
# =========================================================

def generate_customer_profile(df):

    profile = (
        df.groupby("Segment Name")
        .agg(
            Average_Age=("Age", "mean"),
            Average_Income=("Annual Income (k$)", "mean"),
            Average_Spending=("Spending Score (1-100)", "mean"),
            Customers=("CustomerID", "count")
        )
        .round(2)
    )

    print("\n========== CUSTOMER PROFILE ==========")

    print(profile)

    profile.to_csv(
        OUTPUT_DIR / "customer_profile.csv"
    )

    comparisons = [
        ("Age", "Age Comparison", "age_comparison.png"),
        (
            "Annual Income (k$)",
            "Income Comparison",
            "income_comparison.png"
        ),
        (
            "Spending Score (1-100)",
            "Spending Comparison",
            "spending_comparison.png"
        )
    ]

    for column, title, filename in comparisons:

        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=df,
            x="Segment Name",
            y=column
        )

        plt.title(title)
        plt.xlabel("Customer Segment")
        plt.ylabel(column)
        plt.xticks(rotation=45, ha="right")

        save_plot(filename)

    return profile


# =========================================================
# 11. CUSTOMER VALUE ANALYSIS
# =========================================================

def analyze_customer_value(df):

    income_median = df["Annual Income (k$)"].median()

    spending_median = df["Spending Score (1-100)"].median()

    high_value = df[
        (df["Annual Income (k$)"] >= income_median)
        &
        (df["Spending Score (1-100)"] >= spending_median)
    ]

    low_spending = df[
        df["Spending Score (1-100)"]
        <= df["Spending Score (1-100)"].quantile(0.25)
    ]

    low_income = df[
        df["Annual Income (k$)"]
        <= df["Annual Income (k$)"].quantile(0.25)
    ]

    print("\n========== CUSTOMER VALUE ANALYSIS ==========")

    print("High-income and high-spending customers:", len(high_value))
    print("Low-spending customers:", len(low_spending))
    print("Low-income customers:", len(low_income))

    high_value.to_csv(
        OUTPUT_DIR / "high_value_customers.csv",
        index=False
    )

    low_spending.to_csv(
        OUTPUT_DIR / "low_spending_customers.csv",
        index=False
    )

    low_income.to_csv(
        OUTPUT_DIR / "low_income_customers.csv",
        index=False
    )


# =========================================================
# 12. ADVANCED CUSTOMER VISUALIZATIONS
# =========================================================

def visualize_segments(df, X_scaled):

    points = PCA(
        n_components=2,
        random_state=10
    ).fit_transform(X_scaled)

    plot_df = df.copy()

    plot_df["PC1"] = points[:, 0]
    plot_df["PC2"] = points[:, 1]

    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Segment Name",
        palette="tab10",
        s=80
    )

    plt.title("Customer Segments Using PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.legend(
        title="Customer Segment",
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    save_plot("segments.png")

    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Segment Name",
        palette="tab10",
        s=80
    )

    plt.title("Annual Income vs Spending Score")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")

    plt.legend(
        title="Customer Segment",
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    save_plot("income_vs_spending.png")


# =========================================================
# 13. BUSINESS INSIGHTS REPORT
# =========================================================

def generate_business_insights(df, profile):

    highest_income = profile["Average_Income"].idxmax()

    highest_spending = profile["Average_Spending"].idxmax()

    lowest_spending = profile["Average_Spending"].idxmin()

    largest_segment = profile["Customers"].idxmax()

    smallest_segment = profile["Customers"].idxmin()

    report = [
        "CUSTOMER SEGMENTATION - BUSINESS INSIGHTS",
        "=" * 55,
        f"Total customers analyzed: {len(df)}",
        f"Total customer segments: {df['Segment'].nunique()}",
        "",
        "1. HIGHEST INCOME SEGMENT",
        str(highest_income),
        (
            "Average income: "
            f"{profile.loc[highest_income, 'Average_Income']:.2f} k$"
        ),
        "",
        "2. HIGHEST SPENDING SEGMENT",
        str(highest_spending),
        (
            "Average spending score: "
            f"{profile.loc[highest_spending, 'Average_Spending']:.2f}"
        ),
        "",
        "3. LOWEST SPENDING SEGMENT",
        str(lowest_spending),
        (
            "Average spending score: "
            f"{profile.loc[lowest_spending, 'Average_Spending']:.2f}"
        ),
        "",
        "4. LARGEST CUSTOMER SEGMENT",
        str(largest_segment),
        (
            "Number of customers: "
            f"{int(profile.loc[largest_segment, 'Customers'])}"
        ),
        "",
        "5. SMALLEST CUSTOMER SEGMENT",
        str(smallest_segment),
        (
            "Number of customers: "
            f"{int(profile.loc[smallest_segment, 'Customers'])}"
        ),
        "",
        "6. BUSINESS RECOMMENDATIONS",
        "- Consider loyalty rewards for high-spending customers.",
        "- Offer personalized promotions to low-spending customers.",
        "- Explore premium products for high-income customers.",
        "- Develop targeted campaigns for different customer segments.",
        "",
        (
            "Note: These insights are descriptive and based on the "
            "available dataset. They are not predictions of future behavior."
        )
    ]

    report_text = "\n".join(report)

    print("\n========== BUSINESS INSIGHTS ==========")

    print(report_text)

    with open(
        OUTPUT_DIR / "business_insights.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)


# =========================================================
# 14. MAIN FUNCTION
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 1: Load and clean data
    df = load_and_clean_data()

    # Step 2: Encode and scale features
    X_scaled = preprocess_features(df)

    # Step 3: Evaluate clustering
    results_df = evaluate_clusters(X_scaled)

    plot_evaluation(results_df)

    # Step 4: Evaluate stability
    stability_df = evaluate_stability(X_scaled)

    # Step 5: Train final clustering model
    df, best_k = train_final_model(
        df,
        X_scaled,
        results_df
    )

    # Step 6: Analyze cluster sizes
    analyze_cluster_sizes(df)

    # Step 7: Individual silhouette analysis
    analyze_individual_silhouette(
        df,
        X_scaled
    )

    # Step 8: Assign meaningful segment names
    df, _ = assign_segment_names(df)

    # Step 9: Gender analysis
    analyze_gender_distribution(df)

    # Step 10: Customer profile
    profile = generate_customer_profile(df)

    # Step 11: Customer value analysis
    analyze_customer_value(df)

    # Step 12: Visualizations
    visualize_segments(
        df,
        X_scaled
    )

    # Step 13: Business insights
    generate_business_insights(
        df,
        profile
    )

    # Final customer dataset
    df.to_csv(
        OUTPUT_DIR / "customers_with_segments.csv",
        index=False
    )

    selected_stability = stability_df.loc[
        stability_df["K"] == best_k,
        "Mean Stability (ARI)"
    ].iloc[0]

    print("\n========== FINAL PROJECT SUMMARY ==========")

    print("Selected K:", best_k)

    print(f"Mean Stability: {selected_stability:.4f}")

    print("Total Customers:", len(df))

    print("Total Segments:", df["Segment"].nunique())

    print("\nAll customer segmentation tasks completed successfully.")

    print("\nOutput folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
