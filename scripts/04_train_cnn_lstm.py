import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_cic_ddos2019, load_and_split
from src.preprocess import handle_missing_values, remove_infinite_values, normalize_features
from src.feature_selector import remove_highly_correlated_features
from src.cnn_lstm_model import build_cnn_lstm_model, create_sequences_for_lstm, train_cnn_lstm, evaluate_cnn_lstm
from src.config import MAX_SEQUENCE_LENGTH

if __name__ == "__main__":
    print("=" * 60)
    print("SCRIPT 4: Training CNN-LSTM Model")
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
    
    print("\nCreating sequences for LSTM...")
    X_train_seq, y_train_seq = create_sequences_for_lstm(X_train.values, y_train.values, MAX_SEQUENCE_LENGTH)
    X_val_seq, y_val_seq = create_sequences_for_lstm(X_val.values, y_val.values, MAX_SEQUENCE_LENGTH)
    X_test_seq, y_test_seq = create_sequences_for_lstm(X_test.values, y_test.values, MAX_SEQUENCE_LENGTH)
    
    print(f"  Training sequences: {X_train_seq.shape}")
    print(f"  Validation sequences: {X_val_seq.shape}")
    print(f"  Test sequences: {X_test_seq.shape}")
    
    input_shape = (MAX_SEQUENCE_LENGTH, X_train_seq.shape[2])
    model = build_cnn_lstm_model(input_shape)
    
    history = train_cnn_lstm(model, X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    
    test_metrics = evaluate_cnn_lstm(model, X_test_seq, y_test_seq)
    
    print("\n" + "=" * 60)
    print("CNN-LSTM Training Complete!")
    print("=" * 60)