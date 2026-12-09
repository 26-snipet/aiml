import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

INPUT_PATH = "data/processed_mental_health_dataset.csv"
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def load_data(file_path: str):
    """Loads processed dataset and splits into features (X) and target (y)."""
    df = pd.read_csv(file_path)
    X = df.drop(columns=["depression_level"])
    y = df["depression_level"]
    return X, y


def split_and_scale(X: pd.DataFrame, y: pd.Series):
    """Performs stratified train-test split and standardizes continuous features."""
    # Stratified split is required to maintain the ~2.6% minority class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Standardize numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert back to DataFrame to keep feature names intact for SHAP
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series):
    """Trains a cost-sensitive XGBoost Classifier to handle severe class imbalance."""
    # Compute scale_pos_weight = (negative count / positive count)
    neg_count, pos_count = np.bincount(y_train)
    scale_weight = neg_count / pos_count

    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series):
    """Prints evaluation metrics optimized for imbalanced classification."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 40)
    print("      MODEL EVALUATION REPORT")
    print("=" * 40)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    print("=" * 40)


def run_training_pipeline():
    print("\n--- STARTING MODEL TRAINING PIPELINE ---")
    X, y = load_data(INPUT_PATH)

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    model = train_xgboost(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    # Save model, scaler, and test set for SHAP explainability in Step 5
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "xgboost_model.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.joblib"))
    X_test.to_csv(os.path.join(ARTIFACTS_DIR, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(ARTIFACTS_DIR, "y_test.csv"), index=False)

    print(f"\n[SAVED] Model and Scaler exported to '{ARTIFACTS_DIR}/'")
    print("--- TRAINING PIPELINE COMPLETE ---\n")


if __name__ == "__main__":
    run_training_pipeline()