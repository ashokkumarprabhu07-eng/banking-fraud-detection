# 🛡️ Banking Fraud Detection — Data Science & Analytics Project

An end-to-end **Banking Fraud Detection** project built with Python covering **Data Cleaning, Exploratory Data Analysis (EDA), Visualizations, Machine Learning Prediction Models, and Interactive Dashboard Creation**.

![Dashboard Overview](outputs/screenshots/01_dashboard_overview.png)

---

## 📌 Project Checklist

| Requirement | Status | Artifact Location |
|---|---|---|
| Dataset Files (Raw + Cleaned) | ✅ Done | [`data/raw/`](data/raw/) & [`data/processed/`](data/processed/) |
| Data Cleaning & Feature Engineering | ✅ Done | [`scripts/run_pipeline.py`](scripts/run_pipeline.py), [`outputs/data_cleaning_report.json`](outputs/data_cleaning_report.json) |
| Exploratory Data Analysis & Insights | ✅ Done | [`outputs/eda_summary.json`](outputs/eda_summary.json), [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) |
| Graphs & Charts (9 High-DPI PNGs) | ✅ Done | [`outputs/charts/`](outputs/charts/) |
| Prediction Models (4 ML Models Compared) | ✅ Done | [`models/model_comparison.csv`](models/model_comparison.csv), [`models/best_model.joblib`](models/best_model.joblib) |
| Executed Jupyter Notebook | ✅ Done | [`notebooks/fraud_detection_analysis.ipynb`](notebooks/fraud_detection_analysis.ipynb) |
| Interactive Dashboard (Streamlit + Offline HTML) | ✅ Done | [`dashboard/app.py`](dashboard/app.py), [`dashboard/dashboard_static.html`](dashboard/dashboard_static.html) |
| Output Screenshots | ✅ Done | [`outputs/screenshots/`](outputs/screenshots/) |
| Documentation & Data Dictionary | ✅ Done | [`README.md`](README.md), [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md), [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) |

---

## 📂 Repository Structure

```text
banking-fraud-detection/
├── data/
│   ├── raw/banking_transactions_raw.csv             # 12,180 raw rows (with injected quality issues)
│   └── processed/banking_transactions_cleaned.csv   # 12,000 clean, feature-engineered rows
├── notebooks/
│   └── fraud_detection_analysis.ipynb               # Executed Jupyter notebook with inline outputs
├── scripts/
│   ├── generate_dataset.py                          # Reproducible dataset generator (seed=42)
│   ├── run_pipeline.py                              # End-to-end cleaning, EDA, charts, modeling & HTML dashboard
│   ├── build_notebook.py                            # Builds & executes the Jupyter notebook
│   └── capture_screenshots.py                       # Captures dashboard & report screenshots via headless Chrome
├── dashboard/
│   ├── app.py                                       # Interactive Streamlit app + live fraud risk predictor
│   └── dashboard_static.html                        # Standalone offline interactive HTML dashboard
├── models/
│   ├── best_model.joblib                            # Trained best scikit-learn pipeline (Logistic Regression)
│   ├── model_comparison.csv                         # Evaluation metrics across 4 ML models
│   ├── feature_importance.csv                       # Ranked feature importance scores
│   └── model_metadata.json                          # Training/test split metadata
├── outputs/
│   ├── charts/                                      # 9 publication-ready PNG visualizations
│   ├── screenshots/                                 # 5 dashboard & output summary screenshots
│   ├── data_cleaning_report.json                    # Before vs. after cleaning audit stats
│   ├── eda_summary.json                             # Key analytical findings
│   ├── high_risk_alerts_sample.csv                  # Top 250 flagged test transactions
│   └── terminal_pipeline_output.txt                 # Console execution log
├── docs/
│   ├── PROJECT_REPORT.md                            # Full analytical report & business recommendations
│   └── DATA_DICTIONARY.md                           # Column definitions & engineered features
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Key Results Summary

### 1. Data Cleaning Audit
| Issue | Before | After | Resolution |
|---|---|---|---|
| Total Rows | 12,180 | 12,000 | Removed **180 exact duplicate rows** |
| Missing Cells | 1,446 | **0** | Median (numeric) & Mode (categorical) imputation |
| Currency Strings (`$`, `,`) | 80 | 0 | Regex cleaned & cast to float |
| Negative Amounts | 35 | 0 | Corrected sign to positive magnitude |
| Extreme Corrupt Outliers | 18 | 0 | Capped at 99.85th percentile (`$4,244.45`) |
| Invalid Customer Ages (`<18` / `>100`) | 25 | 0 | Replaced with median age (`41`) |
| Whitespace / Inconsistent Casing | 220+ | 0 | Trimmed & standardized categorical labels |

![Data Cleaning Summary](outputs/screenshots/03_data_cleaning_summary.png)

### 2. Exploratory Data Analysis Highlights
- **Fraud Volume Disproportion:** Fraudulent transactions are **6.84%** of count (`821 / 12,000`), yet account for **16.75%** of total dollar volume (`$338,512.41` of `$2,021,524.95`).
- **Transaction Size:** Average fraud transaction is **$412.32** vs. **$150.55** for legitimate transactions (**2.74× higher**).
- **Cross-Border Risk:** International transactions show **19.22%** fraud rate vs. **5.23%** domestic (**3.67× higher**).
- **Device Risk:** New/unrecognized devices show **13.74%** fraud rate vs. **5.69%** known devices (**2.41× higher**).
- **Overnight Spike:** Late-night transactions (00:00–04:00) have a **12.77%** fraud rate vs. **6.52%** daytime.
- **Top Risk Segments:**
  - Merchant Category: **Luxury Goods (18.67%)**
  - Transaction Type: **Online (9.04%)**
  - Country: **Russia (28.80%)**

### 3. Prediction Models Performance (Stratified 75/25 Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** ★ *(Selected)* | 85.83% | 30.22% | **81.95%** | 0.4415 | **0.9222** | **0.6075** |
| **Gradient Boosting** | **94.57%** | **65.00%** | 44.39% | **0.5275** | 0.9106 | 0.5641 |
| **Random Forest** | 92.67% | 46.48% | 48.29% | 0.4737 | 0.9021 | 0.5374 |
| **Decision Tree** | 82.37% | 22.45% | 64.39% | 0.3329 | 0.7942 | 0.4451 |

> **Why Logistic Regression was selected as primary scorer:** In banking fraud detection, missing real fraud (false negatives) is typically far costlier than requesting step-up verification. Logistic Regression achieved the highest **ROC-AUC (0.9222)**, **PR-AUC (0.6075)**, and **Recall (81.95%)**. For automated blocking where precision matters most, **Gradient Boosting** achieves the best **F1-Score (0.5275)** and **Precision (65.00%)**.

![Model ROC & PR Curves](outputs/charts/07_model_comparison_roc_pr.png)

---

## 🖼️ Visualizations & Output Screenshots

| Class Imbalance | Amount Distribution |
|---|---|
| ![Class Distribution](outputs/charts/01_class_distribution.png) | ![Amount Distribution](outputs/charts/02_amount_distribution_by_fraud.png) |

| Category & Channel Risk | Temporal Patterns |
|---|---|
| ![Category & Channel](outputs/charts/03_fraud_rate_by_category_channel.png) | ![Temporal Patterns](outputs/charts/04_temporal_fraud_patterns.png) |

| Geo & Device Signals | Correlation Heatmap |
|---|---|
| ![Geo & Device](outputs/charts/05_geo_device_risk_analysis.png) | ![Correlation Heatmap](outputs/charts/06_correlation_heatmap.png) |

| Confusion Matrices | Feature Importance |
|---|---|
| ![Confusion Matrices](outputs/charts/08_confusion_matrices.png) | ![Feature Importance](outputs/charts/09_feature_importance.png) |

| Model Evaluation Console Output | Full Dashboard View |
|---|---|
| ![Model Eval Summary](outputs/screenshots/04_model_evaluation_summary.png) | ![Dashboard Fullpage](outputs/screenshots/02_dashboard_fullpage.png) |

---

## 🚀 How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate dataset & re-run full pipeline
python scripts/generate_dataset.py
python scripts/run_pipeline.py

# 3. Rebuild & execute Jupyter notebook
python scripts/build_notebook.py

# 4. Launch interactive Streamlit dashboard
streamlit run dashboard/app.py

# 5. Or open the standalone offline HTML dashboard directly in any browser:
#    dashboard/dashboard_static.html
```

---

## 📚 Dataset Source & Public Equivalents
This project uses a deterministic, domain-realistic synthetic banking transactions dataset generated by [`scripts/generate_dataset.py`](scripts/generate_dataset.py) (with intentionally injected real-world quality issues to demonstrate genuine data cleaning). Equivalent public datasets for further experimentation:
- [Credit Card Fraud Detection — ULB (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [PaySim Synthetic Financial Datasets for Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/ealaxi/paysim1)
