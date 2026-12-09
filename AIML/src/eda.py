import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

file_path = "data/mental_health_dataset.csv"



# Styling configuration
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.autolayout": True})

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_dataset(file_path: str) -> pd.DataFrame:
    """Loads the CSV dataset into a Pandas DataFrame."""
    return pd.read_csv(file_path)


def plot_target_distribution(df: pd.DataFrame, target_col: str) -> None:
    """Plots and saves the count distribution of depression_level."""
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(
        data=df, x=target_col, hue=target_col, palette="viridis", legend=False
    )
    plt.title("Target Distribution: Depression Level", fontweight="bold", fontsize=14)
    plt.xlabel("Depression Level")
    plt.ylabel("Student Count")

    # Annotate bar counts
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="center",
            xytext=(0, 5),
            textcoords="offset points",
        )

    plot_path = os.path.join(PLOTS_DIR, "01_target_distribution.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] {plot_path}")
    
#---------------------------------------

def plot_numerical_distributions(df: pd.DataFrame, num_cols: list[str]) -> None:
    """Plots histograms with KDE curves for numerical features."""
    if not num_cols:
        return

    rows = (len(num_cols) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="teal")
        axes[i].set_title(col.replace("_", " ").title(), fontweight="bold")
        axes[i].set_xlabel("")


    # Hide extra subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        

    plot_path = os.path.join(PLOTS_DIR, "02_numerical_distributions.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] {plot_path}")


def plot_categorical_distributions(df: pd.DataFrame, cat_cols: list[str]) -> None:
    """Plots frequency distributions for categorical features."""
    if not cat_cols:
        return

    rows = (len(cat_cols) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        sns.countplot(
            data=df,
            x=col,
            ax=axes[i],
            hue=col,
            palette="magma",
            legend=False,
        )
        axes[i].set_title(col.replace("_", " ").title(), fontweight="bold")
        axes[i].tick_params(axis="x", rotation=30)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plot_path = os.path.join(PLOTS_DIR, "03_categorical_distributions.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] {plot_path}")


def plot_correlation_heatmap(df: pd.DataFrame, num_cols: list[str]) -> None:
    """Plots the Pearson correlation matrix for numerical attributes."""
    plt.figure(figsize=(10, 8))
    corr = df[num_cols].corr()

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
    )
    plt.title("Numerical Feature Correlation Matrix", fontweight="bold", fontsize=14)

    plot_path = os.path.join(PLOTS_DIR, "04_correlation_heatmap.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] {plot_path}")


def plot_features_vs_target(
    df: pd.DataFrame, num_cols: list[str], target_col: str
) -> None:
    """Plots relationships between continuous numerical metrics and depression level."""
    # Exclude target from numeric features array if present
    features = [col for col in num_cols if col != target_col]

    rows = (len(features) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(features):
        sns.boxplot(
            data=df,
            x=target_col,
            y=col,
            ax=axes[i],
            hue=target_col,
            palette="Set2",
            legend=False,
        )
        axes[i].set_title(
            f"{col.replace('_', ' ').title()} vs {target_col.replace('_', ' ').title()}",
            fontweight="bold",
        )

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plot_path = os.path.join(PLOTS_DIR, "05_features_vs_target.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] {plot_path}")


def run_eda(file_path: str) -> None:
    """Main execution pipeline tailored to the Student Mental Health dataset."""
    df = load_dataset(file_path)

    # Explicit schema mapping based on your column list
    target_col = "depression_level"

    # Separate numerical and categorical columns dynamically based on types
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Ensure target column is excluded from general categorical plots
    if target_col in cat_cols:
        cat_cols.remove(target_col)

    print("\n--- STARTING AUTOMATED EDA PIPELINE ---")
    plot_target_distribution(df, target_col)
    plot_numerical_distributions(df, num_cols)
    plot_categorical_distributions(df, cat_cols)
    plot_correlation_heatmap(df, num_cols)
    plot_features_vs_target(df, num_cols, target_col)
    print("--- EDA PIPELINE COMPLETE ---\n")


if __name__ == "__main__":
    DATA_PATH = "data/mental_health_dataset.csv"
    run_eda(file_path=DATA_PATH)