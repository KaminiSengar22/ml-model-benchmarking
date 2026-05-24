# ML Model Benchmarking & Comparison

A systematic, research-grade comparison of 6 machine learning classification algorithms on the **UCI Student Dropout & Academic Success** dataset (2022). Covers end-to-end ML pipeline: data preprocessing → model training → evaluation → experiment tracking.

---

## Problem Statement

Predicting student outcomes (Graduate / Dropout / Enrolled) using demographic, academic, and socioeconomic features. This is a real-world multi-class classification problem that lets us rigorously compare how different ML algorithms perform under identical conditions.

---

## Models Benchmarked

| Model | Type |
|---|---|
| Logistic Regression | Linear |
| Random Forest | Ensemble (Bagging) |
| Support Vector Machine | Kernel-based |
| XGBoost | Ensemble (Boosting) |
| K-Nearest Neighbors | Instance-based |
| Naive Bayes | Probabilistic |

---

## Dataset

- **Name:** Predict Students' Dropout and Academic Success
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **Year:** 2022
- **Rows:** 4,424 students
- **Features:** 36 (academic, demographic, macroeconomic)
- **Target:** Graduate / Dropout / Enrolled (3 classes)
- **License:** CC BY 4.0

---

## Project Structure

```
ml-model-benchmarking/
├── data/
│   └── dataset.csv              ← downloaded dataset
├── notebooks/
│   └── eda.py                   ← exploratory data analysis
├── src/
│   ├── preprocess.py            ← data cleaning, encoding, scaling, splitting
│   ├── train.py                 ← train all 6 models + MLflow logging
│   └── evaluate.py              ← all evaluation plots
├── results/
│   ├── eda/                     ← EDA charts
│   ├── benchmark_comparison.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── training_time.png
├── requirements.txt
└── .gitignore
```

---

## Setup & Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ml-model-benchmarking.git
cd ml-model-benchmarking

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Download

1. Go to: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
2. Click **Download** → extract the zip
3. Rename the CSV file to `dataset.csv`
4. Place it inside the `data/` folder

---

## How to Run

```bash
# Step 1: EDA
python notebooks/eda.py

# Step 2: Full pipeline (preprocess + train + evaluate + save all plots)
python src/evaluate.py

# Step 3: View MLflow experiment dashboard
mlflow ui
# Open browser → http://localhost:5000
```

---

## Results

### Benchmark Comparison
![Benchmark](results/benchmark_comparison.png)

### Confusion Matrices
![Confusion Matrices](results/confusion_matrices.png)

### ROC Curves
![ROC Curves](results/roc_curves.png)

### Feature Importance (Random Forest)
![Feature Importance](results/feature_importance.png)

### Training Time
![Training Time](results/training_time.png)

---

## Key Findings

- **Best accuracy:** XGBoost and Random Forest consistently outperform linear models
- **Fastest training:** Naive Bayes and Logistic Regression are orders of magnitude faster
- **Most important features:** Curricular units credited/approved in semester 1 & 2 are the strongest predictors
- **Class imbalance:** "Enrolled" class is harder to predict (visible in confusion matrices)

---

## Tech Stack

`Python 3.10` · `Scikit-learn` · `XGBoost` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `MLflow`

---

## Author

**Kamini Sengar** — AI & ML Engineer  
[GitHub](https://github.com/KaminiSengar22) · [LinkedIn](https://linkedin.com/in/kamini-sengar-3b7a5320a)
