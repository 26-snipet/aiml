import os
import pandas as pd
import numpy as np

DATA_PATH = "data/mental_health_dataset.csv"
PROCESSED_PATH = "data/processed_mental_health_dataset.csv"


def load_dataset(file_path: str) -> pd.DataFrame:
    """Loads the CSV dataset into a Pandas DataFrame."""
    return pd.read_csv(file_path)


def clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strips whitespace and converts all string columns to lowercase."""
    df = df.copy()
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates domain-specific numerical ratios and interaction terms."""
    df = df.copy()

    # 1. Compound Psychological Distress Index (Stress x Anxiety)
    df["distress_index"] = df["stress_level"] * df["anxiety_level"]

    # 2. Sleep-to-Screen Ratio
    df["sleep_screen_ratio"] = df["screen_time_before_sleep"] / (df["sleep_hours"] + 1e-5)

    # 3. Daily Social Media Burden relative to sleep duration
    df["social_media_sleep_impact"] = df["daily_social_media_hours"] / (df["sleep_hours"] + 1e-5)

    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies ordinal mapping and One-Hot Encoding to all categorical attributes."""
    df = df.copy()

    # Ordinal mapping for social interaction level
    social_map = {"low": 0, "medium": 1, "high": 2}
    if "social_interaction_level" in df.columns:
        df["social_interaction_level"] = df["social_interaction_level"].map(social_map)
  
      
    # One-hot encoding for all remaining text/object columns (gender, platform_usage)
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True, dtype=int)

    # Ensure all boolean columns are converted to integers
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df


def run_preprocessing(file_path: str, output_path: str) -> None:
    """Main execution pipeline for dataset transformation."""
    df = load_dataset(file_path)

    print("\n--- STARTING PREPROCESSING & FEATURE ENGINEERING ---")
    
    # 1. Clean String Inputs
    df_clean = clean_string_columns(df)

    # 2. Feature Engineering
    df_featured = engineer_features(df_clean)
    
    # 3. Categorical Encoding
    df_processed = encode_categorical_features(df_featured)

    # Verify that no non-numeric columns remain
    non_numeric = df_processed.select_dtypes(exclude=["number", "int", "float", "int64", "float64", "int32"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Remaining non-numeric columns found: {non_numeric}")

    # Save output dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_processed.to_csv(output_path, index=False)

    print(f"Original shape: {df.shape} | Processed shape: {df_processed.shape}")
    print(f"[SAVED] {output_path}")
    print("All columns successfully converted to numeric data types!")
    print("--- PREPROCESSING COMPLETE ---\n")


if __name__ == "__main__":
    run_preprocessing(file_path=DATA_PATH, output_path=PROCESSED_PATH)