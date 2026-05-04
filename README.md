# Hybrid Machine Learning-Based Real-Time DDoS Detection and Mitigation

**Master Thesis**  
**Author:** Mohammed Kassim Cherukodan  
**Institution:** Vytautas Magnus University, Faculty of Informatics  
**Programme:** Applied Informatics, State Code 6211BX012  
**Year:** 2026

---

## 📌 Project Overview

This repository contains the implementation of a **hybrid machine learning framework** for detecting and mitigating Distributed Denial of Service (DDoS) attacks in real time.

The system integrates:
- Traditional Machine Learning models (**Support Vector Machine, Random Forest**)
- Deep Learning (**CNN-LSTM hybrid model**)
- Real-time mitigation mechanisms (**rate limiting and traffic filtering**)

Dataset used:
- CIC-DDoS2019

Evaluation metrics:
- Accuracy  
- Precision  
- Recall  
- F1-score  
- ROC-AUC  

---

## ⚙️ Full Setup & Execution (All-in-One)

```bash
# STEP 1: Create Project Directory
mkdir thesis-ddos-cnn-lstm
cd thesis-ddos-cnn-lstm

# Create required folders
mkdir -p data models results results/figures results/tables src scripts mitigation notebooks

# STEP 2: Install Dependencies
pip install -r requirements.txt

# STEP 3: Configure Kaggle API

# Option 1: Environment variable
export KAGGLE_API_TOKEN="your_kaggle_api_token_here"

# Option 2: Credentials file
mkdir -p ~/.kaggle
echo '{"username":"your_username","key":"your_key"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# STEP 4: Execute Full Pipeline
python scripts/01_download_dataset.py
python scripts/02_preprocess_data.py
python scripts/03_train_baselines.py
python scripts/04_train_cnn_lstm.py
python scripts/05_evaluate_models.py
python scripts/06_test_mitigation.py
python scripts/07_generate_chapter2_graphs.py