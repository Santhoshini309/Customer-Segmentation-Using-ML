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
    """Load the dataset and perform basic validation and cleaning."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("\nOriginal dataset shape:", df.shape)

    # 1. Validate required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only the columns required for this project
    df = df[REQUIRED_COLUMNS].copy()

    # 2. Remove completely duplicated records
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        print(f"Removing {duplicate_count} duplicate records.")
        df = df.drop_duplicates()

    # 3. Clean Gender values
    df["Gender"] = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    valid_genders = ["Male", "Female"]

    invalid_gender = ~df["Gender"].isin(valid_genders)

    if invalid_gender.any():
        invalid_values = df.loc[invalid_gender, "Gender"].unique()

        raise ValueError(
            f"Unexpected Gender values found: {invalid_values}"
        )

    # 4. Convert numeric columns into numeric data types
    numeric_columns = [
        "CustomerID",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Handle missing and invalid numeric values
    missing_count = df.isnull().sum().sum()

    if missing_count > 0:
        print(f"Removing rows containing {missing_count} missing values.")
        df = df.dropna()

    # 6. Validate CustomerID
    if (df["CustomerID"] <= 0).any():
        raise ValueError("CustomerID must contain positive values.")

    if (df["CustomerID"] % 1 != 0).any():
        raise ValueError("CustomerID must contain integer values.")

    if df["CustomerID"].duplicated().any():
        raise ValueError(
            "Duplicate CustomerID values found. "
            "Please inspect the dataset before continuing."
        )

    df["CustomerID"] = df["CustomerID"].astype(int)

    # 7. Validate Age
    if ((df["Age"] <= 0) | (df["Age"] > 120)).any():
        raise ValueError("Invalid Age values found.")

    # 8. Validate Annual Income
    if (df["Annual Income (k$)"] < 0).any():
        raise ValueError("Annual Income cannot be negative.")

    # 9. Validate Spending Score
    if (
        (df["Spending Score (1-100)"] < 1)
        | (df["Spending Score (1-100)"] > 100)
    ).any():
        raise ValueError("Spending Score must be between 1 and 100.")

    # Final dataset information
    print("\nData cleaning completed.")
    print("Final dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDataset information:")
    print(df.info())

    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Load and clean dataset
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

    # Encode Gender
    df["Gender"] = df["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    X = df.drop(columns=["CustomerID"])

    # Find the best number of clusters
    scores = {}

    for k in range(2, 11):
        labels = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=10
        ).fit_predict(X)

        scores[k] = silhouette_score(X, labels)

        print(f"k={k}: silhouette={scores[k]:.3f}")

    plt.plot(list(scores), list(scores.values()), "-o")
    plt.xlabel("Number of clusters k")
    plt.ylabel("Average silhouette")
    save("silhouette.png")

    # Train final K-Means model
    best_k = max(scores, key=scores.get)

    model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=10
    )

    df["Segment"] = model.fit_predict(X)

    # PCA visualization
    points = PCA(n_components=2, random_state=10).fit_transform(X)

    sns.scatterplot(
        x=points[:, 0],
        y=points[:, 1],
        hue=df["Segment"],
        palette="bright"
    )

    plt.title(
        f"Customer segments (k={best_k}, shown with PCA)"
    )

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

    profile.to_csv(OUT / "segment_profile.csv")

    df.to_csv(
        OUT / "customers_with_segments.csv",
        index=False
    )

    print("\nCustomer segmentation completed successfully.")


if __name__ == "__main__":
    main()
