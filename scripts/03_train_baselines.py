import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_cic_ddos2019, load_and_split
from src.preprocess import handle_missing_values, remove_infinite_values, normalize_features
from src.feature_selector import remove_highly_correlated_features
from src.baseline_models import train_random_forest, train_svm, evaluate_baseline_on_test

if __name__ == "__main__":
    print("=" * 60)
    print("SCRIPT 3: Training Baseline Models")
    print("=" * 60)
    
    df = load_cic_ddos2019()
    
    df = handle_missing_values(df)
    df = remove_infinite_values(df)
    
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split(df)
    
    X_train, X_val, X_test, scaler = normalize_features(X_train, X_val, X_test)
    
    kept_features, _ = remove_highly_correlated_features(X_train)
    X_train = X_train[kept_features]
    X_val = X_val[kept_features]
    X_test = X_test[kept_features]
    
    print(f"\nFinal feature set size: {X_train.shape[1]} features")
    
    rf_model, rf_val_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    rf_test_metrics = evaluate_baseline_on_test(rf_model, X_test, y_test, "Random Forest")
    
    svm_model, svm_val_metrics = train_svm(X_train, y_train, X_val, y_val)
    svm_test_metrics = evaluate_baseline_on_test(svm_model, X_test, y_test, "SVM")
    
    print("\n" + "=" * 60)
    print("Baseline Training Complete!")
    print("=" * 60)