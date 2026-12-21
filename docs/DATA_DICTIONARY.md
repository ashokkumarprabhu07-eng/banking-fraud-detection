# Data Dictionary — Banking Fraud Detection Dataset

## Overview
- **Raw File:** `data/raw/banking_transactions_raw.csv` (12,180 rows, 20 columns — includes injected data quality issues)
- **Cleaned File:** `data/processed/banking_transactions_cleaned.csv` (12,000 rows, 31 columns — cleaned & feature-engineered)
- **Generator Script:** `scripts/generate_dataset.py` (deterministic seed `42`)
- **Time Period:** January 1, 2025 – December 31, 2025

> **Equivalent Public Datasets (Kaggle / Open Data):**
> - [Credit Card Fraud Detection (ULB / Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
> - [PaySim Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)

---

## Original Raw Columns

| Column | Type | Description |
|---|---|---|
| `transaction_id` | String | Unique transaction identifier (`TXN-100001` ...) |
| `customer_id` | String | Customer account identifier (`CUST-00001` ...) |
| `timestamp` | Datetime | Date and time when the transaction occurred |
| `amount` | Float | Transaction dollar value (USD); raw CSV contains `$`/comma strings, negatives, missing values & outliers |
| `avg_amount_30d` | Float | Customer's trailing 30-day average spend (USD) |
| `transaction_type` | Category | `POS`, `Online`, `Mobile App`, `ATM`, `Wire Transfer`, `UPI/Instant` |
| `merchant_category` | Category | `Groceries`, `Dining`, `Fuel`, `Utilities`, `Healthcare`, `Electronics`, `Travel`, `Luxury Goods`, `Gaming`, `Crypto/Exchange` |
| `channel` | Category | `Card Present`, `Card Not Present`, `Mobile`, `Web`, `Branch/ATM` |
| `card_type` | Category | `Debit`, `Credit`, `Prepaid` |
| `customer_age` | Float/Int | Customer age in years (raw contains missing & invalid values `<18`/`>100`) |
| `account_tenure_months` | Int | Age of customer's bank account in months |
| `account_balance` | Float | Current account balance (USD) |
| `country` | Category | Transaction country (`India`, `USA`, `UK`, `Singapore`, `UAE`, `Germany`, `Nigeria`, `Russia`, `Brazil`) |
| `is_international` | Binary (0/1) | `1` if transaction occurred outside customer's home country |
| `device_type` | Category | `Mobile iOS`, `Mobile Android`, `Desktop Web`, `POS Terminal`, `ATM Machine` |
| `distance_from_home_km` | Float | Estimated distance between transaction location and customer's home (km) |
| `transactions_last_24h` | Int | Count of transactions performed by customer in the previous 24 hours |
| `failed_pin_attempts` | Int | Number of failed PIN/auth attempts prior to transaction |
| `is_new_device` | Binary (0/1) | `1` if transaction came from an unrecognized/new device |
| `is_fraud` | Binary (0/1) | **Target variable:** `1` = Fraudulent, `0` = Legitimate |

---

## Engineered Features (Added During Data Cleaning)

| Column | Type | Formula / Description |
|---|---|---|
| `hour` | Int (0–23) | Hour extracted from `timestamp` |
| `day_of_week` | Category | Weekday name extracted from `timestamp` |
| `month` | Int (1–12) | Month number |
| `month_name` | String | `YYYY-MM` period label |
| `is_weekend` | Binary (0/1) | `1` if Saturday or Sunday |
| `is_late_night` | Binary (0/1) | `1` if `hour` in `{0, 1, 2, 3, 4}` |
| `amount_to_avg_ratio` | Float | `amount / max(avg_amount_30d, 1.0)` — spend spike indicator |
| `amount_to_balance_ratio` | Float | `amount / max(account_balance, 1.0)` — balance drain indicator |
| `high_risk_country` | Binary (0/1) | `1` if country in `{Nigeria, Russia, Brazil}` |
| `high_risk_merchant` | Binary (0/1) | `1` if merchant in `{Crypto/Exchange, Luxury Goods, Electronics, Gaming}` |
| `risk_label` | Category | Human-readable target label (`Legitimate` / `Fraud`) |
