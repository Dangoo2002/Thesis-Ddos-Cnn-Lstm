import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_cic_ddos2019
from src.config import DATA_DIR

if __name__ == "__main__":
    print("=" * 60)
    print("SCRIPT 1: Downloading CIC-DDoS2019 Dataset")
    print("=" * 60)
    
    df = load_cic_ddos2019()
    
    sample_path = f"{DATA_DIR}/cic_ddos2019_sample.csv"
    df.to_csv(sample_path, index=False)
    print(f"\nDataset sample saved to: {sample_path}")
    
    print(f"\nDataset Info:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns[:10])}...")