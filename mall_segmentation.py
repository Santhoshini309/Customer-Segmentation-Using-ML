"""K-Means segmentation of mall customers."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).parent
OUT = HERE / "outputs" / "mall"

DATA_PATH = HERE / "data" / "Mall_Customers.csv"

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

    # Validate required columns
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

    # Clean Gender values
    df["Gender"] = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    valid_genders = ["Male", "Female"]

    invalid_gender = ~df["Gender"].isin(valid_genders)

    if invalid_gender.any():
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

    # Validate Annual Income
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
    """Encode categorical features and scale all clustering features."""

    # Encode Gender
    df["Gender"] = df["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    # Select features
    X = df.drop(columns=["CustomerID"])

    # Standardize features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\nFeature encoding completed.")
    print("Gender encoded as Male=1 and Female=0.")

    print("\nFeature scaling completed.")
    print("Scaled feature shape:", X_scaled.shape)

    return X_scaled


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1: Load and clean dataset
    df = load_and_clean_data()

    print("\nStatistical summary:")
    print(df.describe())

    # Gender distribution
    sns.countplot(x="Gender", data=df)
    save("gender.png")

    # Feature distributions
    for col, name in [
        ("Age", "age"),
        ("Annual Income (k$)", "income"),
        ("Spending Score (1-100)", "score")
    ]:
        sns.histplot(df[col], kde=True)
        save(f"{name}.png")

    # Step 2: Feature encoding and scaling
    X_scaled = preprocess_features(df)

    # Step 3: Find optimal number of clusters
    scores = {}

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=10
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(X_scaled, labels)

        scores[k] = score

        print(f"k={k}: silhouette={score:.3f}")

    # Silhouette score visualization
    plt.plot(
        list(scores.keys()),
        list(scores.values()),
        "-o"
    )

    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Average silhouette score")
    plt.title("Silhouette Score Analysis")

    save("silhouette.png")

    # Select best K
    best_k = max(scores, key=scores.get)

    print(f"\nBest number of clusters: {best_k}")

    # Final K-Means model
    model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=10
    )

    df["Segment"] = model.fit_predict(X_scaled)

    # PCA visualization
    points = PCA(
        n_components=2,
        random_state=10
    ).fit_transform(X_scaled)

    sns.scatterplot(
        x=points[:, 0],
        y=points[:, 1],
        hue=df["Segment"],
        palette="bright"
    )

    plt.title(
        f"Customer Segments (k={best_k}, PCA Visualization)"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    save("segments.png")

    # Customer segment profile
    profile = (
        df.drop(columns=["CustomerID"])
        .groupby("Segment")
        .mean()
        .round(2)
    )

    profile["Customers"] = df["Segment"].value_counts()

    print("\nCustomer Segment Profile:")
    print(profile)

    # Save results
    profile.to_csv(OUT / "segment_profile.csv")

    df.to_csv(
        OUT / "customers_with_segments.csv",
        index=False
    )

    print("\nCustomer segmentation completed successfully.")

    print("\nGenerated files:")
    print("1. gender.png")
    print("2. age.png")
    print("3. income.png")
    print("4. score.png")
    print("5. silhouette.png")
    print("6. segments.png")
    print("7. segment_profile.csv")
    print("8. customers_with_segments.csv")


if __name__ == "__main__":
    main()
