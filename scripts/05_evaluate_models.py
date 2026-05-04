import sys
import os
import joblib
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_cic_ddos2019, load_and_split
from src.preprocess import handle_missing_values, remove_infinite_values, normalize_features
from src.feature_selector import remove_highly_correlated_features
from src.cnn_lstm_model import create_sequences_for_lstm
from src.evaluation import calculate_all_metrics, format_metrics_table, print_comparison_table, calculate_latency
from src.visualize import plot_confusion_matrix, plot_roc_curves, plot_training_history
from src.config import MODELS_DIR, MAX_SEQUENCE_LENGTH

if __name__ == "__main__":
    print("=" * 60)
    print("SCRIPT 5: Evaluating All Models")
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
    
    rf_model = joblib.load(f"{MODELS_DIR}/random_forest.joblib")
    svm_model = joblib.load(f"{MODELS_DIR}/svm.joblib")
    
    from tensorflow.keras.models import load_model
    cnn_lstm_model = load_model(f"{MODELS_DIR}/cnn_lstm_best.keras")
    
    X_test_seq, y_test_seq = create_sequences_for_lstm(X_test.values, y_test.values, MAX_SEQUENCE_LENGTH)
    
    y_pred_rf = rf_model.predict(X_test)
    y_pred_svm = svm_model.predict(X_test)
    
    y_pred_proba_cnn = cnn_lstm_model.predict(X_test_seq, verbose=0)
    y_pred_cnn = (y_pred_proba_cnn > 0.5).astype(int).flatten()
    
    y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]
    y_pred_proba_svm = svm_model.predict_proba(X_test)[:, 1]
    
    metrics_rf = calculate_all_metrics(y_test, y_pred_rf, y_pred_proba_rf)
    metrics_svm = calculate_all_metrics(y_test, y_pred_svm, y_pred_proba_svm)
    metrics_cnn = calculate_all_metrics(y_test_seq, y_pred_cnn, y_pred_proba_cnn.flatten())
    
    all_metrics = {
        'Random Forest': metrics_rf,
        'SVM': metrics_svm,
        'CNN-LSTM': metrics_cnn
    }
    
    print_comparison_table(all_metrics)
    
    table_df = format_metrics_table(all_metrics)
    table_df.to_csv(f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/results/tables/model_comparison.csv", index=False)
    print("\nComparison table saved to results/tables/model_comparison.csv")
    
    plot_confusion_matrix(metrics_rf['confusion_matrix'], ['Benign', 'Attack'], 'Random Forest Confusion Matrix', 'confusion_matrix_rf')
    plot_confusion_matrix(metrics_svm['confusion_matrix'], ['Benign', 'Attack'], 'SVM Confusion Matrix', 'confusion_matrix_svm')
    plot_confusion_matrix(metrics_cnn['confusion_matrix'], ['Benign', 'Attack'], 'CNN-LSTM Confusion Matrix', 'confusion_matrix_cnn_lstm')
    
    roc_data = [
        ('Random Forest', metrics_rf['fpr'], metrics_rf['tpr'], metrics_rf['roc_auc']),
        ('SVM', metrics_svm['fpr'], metrics_svm['tpr'], metrics_svm['roc_auc']),
        ('CNN-LSTM', metrics_cnn['fpr'], metrics_cnn['tpr'], metrics_cnn['roc_auc'])
    ]
    plot_roc_curves(roc_data, 'roc_curves_comparison')
    
    print("\nLatency Analysis for Real-Time Detection:")
    calculate_latency(rf_model, X_test.values[:1000])
    calculate_latency(svm_model, X_test.values[:1000])
    calculate_latency(cnn_lstm_model, X_test_seq[:1000])
    
    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)