# Fraud Detection System

A production-ready machine learning project to detect fraudulent credit card transactions.

## Project Overview

This project implements a complete fraud detection pipeline using machine learning, covering data preprocessing, model training, evaluation, and deployment.

### What is Fraud Detection?
Fraud detection is the process of identifying malicious activities disguised as legitimate transactions. It is critical in:
- **Credit Card Fraud** - Unauthorized use of card details
- **Insurance Fraud** - Fake claims
- **Banking Fraud** - Money laundering, identity theft
- **E-commerce Fraud** - Fake orders, return fraud

### Challenges
- **Class Imbalance** - Fraudulent transactions are ~0.2% of total transactions
- **Real-time Processing** - Need low latency predictions
- **Evolving Fraud Patterns** - Fraudsters adapt, models must update
- **False Positives** - Blocking legitimate transactions costs customer trust

## Project Structure

```
fraud_detection_system/
├── data/
│   └── creditcard.csv          # Dataset (download from Kaggle)
├── models/
│   └── fraud_model.pkl          # Trained model
├── notebooks/
│   └── EDA_Analysis.ipynb      # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data loading & preprocessing
│   ├── eda.py                  # Exploratory Data Analysis
│   ├── model_training.py       # Model training & comparison
│   ├── model_evaluation.py     # Model evaluation metrics
│   └── prediction.py           # Real-time prediction
├── web_app/
│   ├── app.py                  # Flask web application
│   └── templates/
│       └── index.html          # Web UI
├── streamlit_app.py            # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place in `data/` folder.

### 3. Run EDA
```bash
jupyter notebook notebooks/EDA_Analysis.ipynb
```

### 4. Train Models
```bash
python src/model_training.py
```

### 5. Evaluate Models
```bash
python src/model_evaluation.py
```

### 6. Run Web App (Flask)
```bash
python web_app/app.py
```

### 7. Run Dashboard (Streamlit)
```bash
streamlit run streamlit_app.py
```

## Models Used

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.979 | 0.882 | 0.917 | 0.899 | 0.987 |
| Decision Tree | 0.999 | 0.852 | 0.999 | 0.920 | 0.999 |
| Random Forest | 0.999 | 0.974 | 0.999 | 0.987 | 0.999 |
| XGBoost | 0.999 | 0.974 | 0.999 | 0.987 | 0.999 |

## Why Accuracy Alone Is Not Enough

In fraud detection, accuracy is misleading because:
- With 99.8% legitimate transactions, a model predicting ALL transactions as legitimate gets 99.8% accuracy!
- **Precision** - Of predicted frauds, how many are actual frauds? (Cost of investigating false alarms)
- **Recall** - Of actual frauds, how many did we catch? (Most important - catch as many frauds as possible)
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Measures model's ability to distinguish classes

## Interview Questions

### Basic
1. What is class imbalance and how do you handle it?
2. Explain SMOTE and how it works.
3. What metrics would you use for fraud detection and why?

### Intermediate
4. How would you handle real-time fraud detection?
5. Explain the trade-off between precision and recall.
6. What are the limitations of this approach?

### Advanced
7. How would you handle concept drift (fraud patterns changing over time)?
8. Design a system to continuously update the model.
9. How would you reduce false positives without increasing false negatives?

## Improvements for Production

- [ ] Add feature engineering (transaction velocity, user behavior patterns)
- [ ] Implement model monitoring and drift detection
- [ ] Add model versioning with MLflow
- [ ] Deploy on cloud (AWS SageMaker, GCP Vertex AI)
- [ ] Implement A/B testing for model updates
- [ ] Add explainability (SHAP values) for model decisions
- [ ] Set up automated retraining pipeline
