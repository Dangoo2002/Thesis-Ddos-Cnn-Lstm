"""
Script 2: Data Preprocessing and Feature Selection
"""

import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import (
    handle_missing_values, remove_infinite_values, normalize_features,
    remove_non_numeric_columns, identify_label_column, convert_labels_to_binary
)
from src.feature_selector import remove_highly_correlated_features, compute_feature_importance_rf
from src.config import DATA_DIR, MODELS_DIR

if __name__ == "__main__":
    print("=" * 60)
    print("SCRIPT 2: Data Preprocessing and Feature Selection")
    print("=" * 60)
    
    # Load the saved dataset
    local_path = os.path.join(DATA_DIR, "cic_ddos2019_sample.csv")
    print(f"Loading dataset from: {local_path}")
    df = pd.read_csv(local_path)
    print(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
    
    print("\nStep 1: Handling missing values...")
    df = handle_missing_values(df)
    
    print("\nStep 2: Removing infinite values...")
    df = remove_infinite_values(df)
    
    print("\nStep 3: Identifying label column...")
    label_col, y_labels = identify_label_column(df)
    print(f"Label column preserved: '{label_col}'")
    
    print("\nStep 4: Removing non-numeric columns...")
    df = remove_non_numeric_columns(df, label_col)
    print(f"Remaining columns: {df.shape[1]}")
    
    print("\nStep 5: Converting labels to binary...")
    y = convert_labels_to_binary(df[label_col], label_col)
    
    # Separate features and labels
    feature_cols = [col for col in df.columns if col != label_col]
    X = df[feature_cols].copy()
    print(f"Feature matrix shape: {X.shape}")
    
    print("\nStep 6: Splitting dataset...")
    from sklearn.model_selection import train_test_split
    from src.config import RANDOM_STATE
    
    test_size = 0.15
    val_size = 0.15
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    
    val_relative = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_relative,
        random_state=RANDOM_STATE, stratify=y_train_val
    )
    
    print(f"Training: {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Test: {len(X_test):,}")
    
    print("\nStep 7: Normalizing features...")
    X_train, X_val, X_test, scaler = normalize_features(X_train, X_val, X_test)
    
    print("\nStep 8: Removing highly correlated features...")
    kept_features, dropped = remove_highly_correlated_features(X_train)
    
    X_train = X_train[kept_features]
    X_val = X_val[kept_features]
    X_test = X_test[kept_features]
    
    print(f"Final feature set size: {X_train.shape[1]} features")
    
    print("\nStep 9: Computing feature importance...")
    importances = compute_feature_importance_rf(X_train, y_train)
    
    # Save top features
    top_features = importances.head(10)
    top_features_df = pd.DataFrame({
        'Feature': top_features.index,
        'Importance': top_features.values
    })
    top_features_df.to_csv(os.path.join(DATA_DIR, "top_features.csv"), index=False)
    print("Saved top 10 features to data/top_features.csv")
    
    # Save scaler
    import joblib
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.joblib")
    print(f"Scaler saved to {MODELS_DIR}/scaler.joblib")
    
    # Save preprocessed data
    X_train.to_csv(os.path.join(DATA_DIR, "X_train.csv"), index=False)
    X_val.to_csv(os.path.join(DATA_DIR, "X_val.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"), index=False)
    pd.Series(y_train).to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False)
    pd.Series(y_val).to_csv(os.path.join(DATA_DIR, "y_val.csv"), index=False)
    pd.Series(y_test).to_csv(os.path.join(DATA_DIR, "y_test.csv"), index=False)
    
    print("\nPreprocessing completed successfully!")
    print(f"Preprocessed data saved to {DATA_DIR}/")