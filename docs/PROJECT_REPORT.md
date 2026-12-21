# Banking Fraud Detection — Project Report

## 1. Executive Summary
This project implements an end-to-end **Data Science & Analytics pipeline** for detecting fraudulent banking transactions across **12,000 cleaned 2025 records** (`$2.02M` total transaction volume). Using realistic transaction, customer, device, geographic, and velocity signals, the pipeline audits and cleans raw data, uncovers key fraud risk drivers, compares four supervised machine learning classifiers, and delivers both a live **Streamlit dashboard** and a standalone **offline HTML dashboard**.

**Headline Findings:**
- Fraud accounts for **6.84% of transaction volume by count (821 cases)** but **16.75% by dollar value (`$338,512.41`)**.
- **Logistic Regression (class-weighted)** achieved the strongest ranking and recall performance (**ROC-AUC = 0.9222**, **PR-AUC = 0.6075**, **Recall = 81.95%**).
- **Gradient Boosting** achieved the best precision-recall balance for automated flagging (**F1 = 0.5275**, **Precision = 65.00%**, **Accuracy = 94.57%**).

---

## 2. Methodology

### 2.1 Data Acquisition & Quality Issues
The raw dataset (`data/raw/banking_transactions_raw.csv`, 12,180 rows × 20 columns) simulates real bank transaction logs with injected quality defects:
- **180 exact duplicate rows** (double-ingested retry events)
- **1,446 missing cells** across 7 columns (`customer_age`, `distance_from_home_km`, `device_type`, `merchant_category`, `account_balance`, `country`, `amount`)
- **80 currency-formatted strings** (`$1,234.56`)
- **35 negative amount glitches**
- **18 extreme corrupt amount outliers**
- **25 impossible customer ages** (`-5` and `142`)
- **220+ inconsistent whitespace / casing entries**

### 2.2 Data Cleaning & Feature Engineering
Implemented in `scripts/run_pipeline.py` and verified in `notebooks/fraud_detection_analysis.ipynb`:
1. Deduplicated exact rows (`12,180 → 12,000`).
2. Parsed timestamps and extracted `hour`, `day_of_week`, `month`, `month_name`, `is_weekend`, and `is_late_night`.
3. Cleaned currency formatting via regex, rectified negative signs, capped extreme corrupt outliers at the 99.85th percentile (`$4,244.45`), and imputed missing numeric values with median and categorical values with mode — achieving **0 remaining missing cells**.
4. Engineered domain risk features:
   - `amount_to_avg_ratio` (current spend vs. 30-day baseline)
   - `amount_to_balance_ratio` (potential account drain ratio)
   - `high_risk_country` (`Nigeria`, `Russia`, `Brazil`)
   - `high_risk_merchant` (`Crypto/Exchange`, `Luxury Goods`, `Electronics`, `Gaming`)

### 2.3 Exploratory Analysis Insights
- **Amount Disparity:** Mean fraudulent transaction (`$412.32`) is **2.74× higher** than legitimate transactions (`$150.55`).
- **International Exposure:** Cross-border transactions experience **19.22%** fraud vs. **5.23%** domestic.
- **New Device Risk:** Unrecognized devices show **13.74%** fraud vs. **5.69%** known devices.
- **Time-of-Day Effect:** Late-night transactions (00:00–04:00) show **12.77%** fraud vs. **6.52%** daytime.
- **Channel & Merchant Hotspots:** `Online` (`9.04%`), `Luxury Goods` (`18.67%`), and `Russia` (`28.80%`) lead fraud rates within their respective dimensions.

### 2.4 Modeling & Evaluation Protocol
- Stratified **75% train (9,000) / 25% test (3,000)** split.
- All imputers, scalers, and one-hot encoders wrapped inside `sklearn.Pipeline` to prevent data leakage.
- Evaluated across Accuracy, Precision, Recall, F1-Score, ROC-AUC, and PR-AUC (Average Precision).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 85.83% | 30.22% | 81.95% | 0.4415 | 0.9222 | 0.6075 |
| Gradient Boosting | 94.57% | 65.00% | 44.39% | 0.5275 | 0.9106 | 0.5641 |
| Random Forest | 92.67% | 46.48% | 48.29% | 0.4737 | 0.9021 | 0.5374 |
| Decision Tree | 82.37% | 22.45% | 64.39% | 0.3329 | 0.7942 | 0.4451 |

**Top Predictive Features (Random Forest Importance):**
1. `transactions_last_24h` (`0.179`)
2. `amount_to_avg_ratio` (`0.156`)
3. `amount` (`0.083`)
4. `distance_from_home_km` (`0.067`)
5. `failed_pin_attempts` (`0.059`)
6. `amount_to_balance_ratio` (`0.051`)
7. `high_risk_merchant` (`0.045`)

---

## 3. Business Recommendations
1. **Tiered Risk Decisioning:**
   - Score `< 0.25`: Auto-approve (zero customer friction).
   - Score `0.25 – 0.50`: Step-up authentication (OTP / biometric challenge).
   - Score `≥ 0.50`: Hold and route to fraud analyst queue.
2. **Velocity & Spend-Spike Rules:** Pair ML scores with hard checks on `transactions_last_24h` bursts and transactions exceeding `3×` the customer's 30-day average.
3. **High-Risk Segment Friction:** Apply stricter controls to late-night (`00:00–04:00`), international, and unrecognized-device transactions in `Luxury Goods`, `Crypto/Exchange`, and `Electronics`.
4. **Threshold Tuning & Monitoring:** Retrain monthly to combat concept drift and tune the decision threshold based on fraud loss vs. manual review cost.

---

## 4. Limitations & Future Work
- Dataset is synthetically generated; real production models should be validated on historical bank logs or public datasets (e.g., ULB Credit Card Fraud Detection, PaySim).
- Future enhancements: XGBoost/LightGBM comparison, SHAP per-transaction explainability, cost-sensitive threshold optimization, and real-time API deployment (FastAPI + Docker).
