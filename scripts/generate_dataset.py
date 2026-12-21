"""
Generate a realistic, reproducible Banking Fraud Detection raw dataset.

Includes domain-realistic fraud patterns (~4% fraud rate) plus intentionally
injected real-world data quality issues (missing values, duplicates, currency
strings, inconsistent casing/whitespace, negative amounts, and extreme outliers)
so the Data Cleaning stage performs genuine, auditable preprocessing.

Reference public equivalents documented in README.md:
- Kaggle: Credit Card Fraud Detection (ULB)
- Kaggle: PaySim Synthetic Financial Datasets for Fraud Detection
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 2500
N_TRANSACTIONS = 12000


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(output_path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    # Customer master profiles
    customer_ids = [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)]
    cust_age = np.clip(rng.normal(41, 13, N_CUSTOMERS).round(), 18, 82).astype(int)
    cust_tenure = np.clip(rng.exponential(42, N_CUSTOMERS).round(), 1, 240).astype(int)
    cust_balance = np.clip(rng.lognormal(mean=8.7, sigma=1.1, size=N_CUSTOMERS).round(2), 150.0, 250000.0)
    cust_home_country = rng.choice(
        ["India", "USA", "UK", "Singapore", "UAE", "Germany"],
        size=N_CUSTOMERS,
        p=[0.42, 0.22, 0.12, 0.09, 0.08, 0.07],
    )
    cust_card_type = rng.choice(["Debit", "Credit", "Prepaid"], size=N_CUSTOMERS, p=[0.50, 0.40, 0.10])
    cust_base_spend = np.clip(rng.lognormal(mean=4.3, sigma=0.75, size=N_CUSTOMERS).round(2), 12.0, 1200.0)

    # Sample transactions linked to customers
    cust_idx = rng.integers(0, N_CUSTOMERS, size=N_TRANSACTIONS)
    txn_ids = [f"TXN-{i:06d}" for i in range(100001, 100001 + N_TRANSACTIONS)]

    # Timestamps spread over 2025-01-01 to 2025-12-31
    start_ts = pd.Timestamp("2025-01-01 00:00:00")
    day_offsets = rng.integers(0, 365, size=N_TRANSACTIONS)
    # Realistic diurnal curve (more activity daytime, less 1-5 AM)
    hour_probs = np.array([
        0.015, 0.010, 0.008, 0.008, 0.010, 0.018,
        0.032, 0.048, 0.058, 0.064, 0.066, 0.068,
        0.072, 0.068, 0.064, 0.060, 0.058, 0.056,
        0.054, 0.048, 0.038, 0.030, 0.025, 0.022,
    ])
    hour_probs /= hour_probs.sum()
    hours = rng.choice(np.arange(24), size=N_TRANSACTIONS, p=hour_probs)
    minutes = rng.integers(0, 60, size=N_TRANSACTIONS)
    seconds = rng.integers(0, 60, size=N_TRANSACTIONS)
    timestamps = start_ts + pd.to_timedelta(day_offsets, unit="D") + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m") + pd.to_timedelta(seconds, unit="s")

    # Transaction attributes
    txn_types = rng.choice(
        ["POS", "Online", "Mobile App", "ATM", "Wire Transfer", "UPI/Instant"],
        size=N_TRANSACTIONS,
        p=[0.27, 0.25, 0.18, 0.11, 0.07, 0.12],
    )
    channel_map = {
        "POS": "Card Present",
        "ATM": "Branch/ATM",
        "Online": "Web",
        "Mobile App": "Mobile",
        "UPI/Instant": "Mobile",
        "Wire Transfer": "Card Not Present",
    }
    channels = np.array([channel_map[t] for t in txn_types])

    merchant_categories = rng.choice(
        [
            "Groceries", "Dining", "Fuel", "Utilities", "Healthcare",
            "Electronics", "Travel", "Luxury Goods", "Gaming", "Crypto/Exchange",
        ],
        size=N_TRANSACTIONS,
        p=[0.20, 0.15, 0.11, 0.10, 0.08, 0.11, 0.09, 0.05, 0.06, 0.05],
    )

    device_types = rng.choice(
        ["Mobile iOS", "Mobile Android", "Desktop Web", "POS Terminal", "ATM Machine"],
        size=N_TRANSACTIONS,
        p=[0.24, 0.30, 0.21, 0.16, 0.09],
    )
    # Align device with ATM/POS reasonably
    device_types = np.where(txn_types == "ATM", "ATM Machine", device_types)
    device_types = np.where(txn_types == "POS", "POS Terminal", device_types)

    countries = cust_home_country[cust_idx].copy()
    is_international = (rng.random(N_TRANSACTIONS) < 0.11).astype(int)
    alt_countries = np.array(["India", "USA", "UK", "Singapore", "UAE", "Germany", "Nigeria", "Russia", "Brazil"])
    for i in range(N_TRANSACTIONS):
        if is_international[i] == 1:
            choices = alt_countries[alt_countries != countries[i]]
            countries[i] = rng.choice(choices)

    distance_km = np.where(
        is_international == 1,
        rng.lognormal(mean=7.2, sigma=0.7, size=N_TRANSACTIONS),
        rng.lognormal(mean=2.1, sigma=1.1, size=N_TRANSACTIONS),
    ).round(2)
    distance_km = np.clip(distance_km, 0.1, 14500.0)

    avg_amount_30d = cust_base_spend[cust_idx] * rng.uniform(0.85, 1.15, size=N_TRANSACTIONS)
    avg_amount_30d = np.round(avg_amount_30d, 2)

    # Category multipliers for realistic transaction amounts
    cat_mult = {
        "Groceries": 0.75, "Dining": 0.55, "Fuel": 0.65, "Utilities": 0.90,
        "Healthcare": 1.10, "Electronics": 2.40, "Travel": 2.80,
        "Luxury Goods": 3.50, "Gaming": 0.70, "Crypto/Exchange": 2.90,
    }
    base_amounts = avg_amount_30d * np.array([cat_mult[c] for c in merchant_categories]) * rng.lognormal(0.0, 0.55, size=N_TRANSACTIONS)
    amounts = np.clip(np.round(base_amounts, 2), 1.50, 28000.0)

    txns_last_24h = rng.poisson(lam=2.4, size=N_TRANSACTIONS) + 1
    failed_pin_attempts = rng.choice([0, 1, 2, 3, 4], size=N_TRANSACTIONS, p=[0.84, 0.09, 0.04, 0.02, 0.01])
    is_new_device = (rng.random(N_TRANSACTIONS) < 0.14).astype(int)

    # Compute realistic latent fraud log-odds from domain risk signals
    amount_ratio = amounts / np.maximum(avg_amount_30d, 1.0)
    is_late_night = np.isin(hours, [0, 1, 2, 3, 4]).astype(float)
    high_risk_cat = np.isin(merchant_categories, ["Crypto/Exchange", "Luxury Goods", "Electronics", "Gaming"]).astype(float)
    high_risk_type = np.isin(txn_types, ["Online", "Wire Transfer"]).astype(float)
    high_risk_country = np.isin(countries, ["Nigeria", "Russia", "Brazil"]).astype(float)
    low_tenure = (cust_tenure[cust_idx] < 6).astype(float)

    logit = (
        -6.35
        + 1.35 * np.clip(np.log1p(amount_ratio), 0, 3.2)
        + 1.55 * is_international
        + 1.25 * is_new_device
        + 1.05 * high_risk_cat
        + 0.75 * high_risk_type
        + 0.90 * is_late_night
        + 0.95 * np.clip(failed_pin_attempts, 0, 4)
        + 0.30 * np.clip(txns_last_24h - 3, 0, 8)
        + 0.85 * high_risk_country
        + 0.65 * low_tenure
        + rng.normal(0, 0.65, size=N_TRANSACTIONS)
    )
    fraud_prob = sigmoid(logit)
    is_fraud = (rng.random(N_TRANSACTIONS) < fraud_prob).astype(int)

    # Boost realism slightly on confirmed fraud records (e.g. slightly higher burstiness/amount)
    fraud_mask = is_fraud == 1
    amounts = np.where(fraud_mask & (rng.random(N_TRANSACTIONS) < 0.45), np.round(amounts * rng.uniform(1.4, 2.8, size=N_TRANSACTIONS), 2), amounts)
    txns_last_24h = np.where(fraud_mask & (rng.random(N_TRANSACTIONS) < 0.50), txns_last_24h + rng.integers(2, 6, size=N_TRANSACTIONS), txns_last_24h)

    df = pd.DataFrame({
        "transaction_id": txn_ids,
        "customer_id": [customer_ids[i] for i in cust_idx],
        "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": amounts,
        "avg_amount_30d": avg_amount_30d,
        "transaction_type": txn_types,
        "merchant_category": merchant_categories,
        "channel": channels,
        "card_type": cust_card_type[cust_idx],
        "customer_age": cust_age[cust_idx].astype(float),
        "account_tenure_months": cust_tenure[cust_idx],
        "account_balance": cust_balance[cust_idx],
        "country": countries,
        "is_international": is_international,
        "device_type": device_types,
        "distance_from_home_km": distance_km,
        "transactions_last_24h": txns_last_24h,
        "failed_pin_attempts": failed_pin_attempts,
        "is_new_device": is_new_device,
        "is_fraud": is_fraud,
    })

    # --- Inject realistic raw data quality issues for Data Cleaning ---
    # 1. Missing values across several columns
    for col, frac in [
        ("customer_age", 0.028),
        ("merchant_category", 0.018),
        ("device_type", 0.022),
        ("distance_from_home_km", 0.025),
        ("account_balance", 0.015),
        ("country", 0.010),
    ]:
        missing_idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    # 2. Messy formatting in amount column (currency symbols, commas, negative glitches)
    df["amount"] = df["amount"].astype(object)
    fmt_idx = rng.choice(df.index, size=140, replace=False)
    for i in fmt_idx[:80]:
        val = float(df.loc[i, "amount"])
        df.loc[i, "amount"] = f"${val:,.2f}"
    for i in fmt_idx[80:115]:
        df.loc[i, "amount"] = -abs(float(df.loc[i, "amount"]))
    for i in fmt_idx[115:130]:
        df.loc[i, "amount"] = np.nan
    # Impossible/corrupt extreme outliers
    for i in fmt_idx[130:]:
        df.loc[i, "amount"] = round(float(rng.uniform(95000, 180000)), 2)

    # 3. Inconsistent casing and extra whitespace in categorical fields
    cat_mess_idx = rng.choice(df.index, size=220, replace=False)
    for i in cat_mess_idx[:90]:
        if pd.notna(df.loc[i, "merchant_category"]):
            df.loc[i, "merchant_category"] = f"  {df.loc[i, 'merchant_category'].lower()} "
    for i in cat_mess_idx[90:160]:
        df.loc[i, "transaction_type"] = f" {df.loc[i, 'transaction_type'].upper()}  "
    for i in cat_mess_idx[160:]:
        if pd.notna(df.loc[i, "country"]):
            df.loc[i, "country"] = f" {df.loc[i, 'country'].lower()}"

    # 4. Invalid/corrupted customer ages
    bad_age_idx = rng.choice(df.dropna(subset=["customer_age"]).index, size=25, replace=False)
    df.loc[bad_age_idx[:12], "customer_age"] = -5
    df.loc[bad_age_idx[12:], "customer_age"] = 142

    # 5. Exact duplicate rows (simulating retry/double-ingestion logs)
    dup_sample = df.sample(n=180, random_state=SEED)
    df_raw = pd.concat([df, dup_sample], ignore_index=True)

    # Shuffle rows so duplicates are realistic
    df_raw = df_raw.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(output_path, index=False)

    print(f"Generated raw dataset: {output_path}")
    print(f"Shape: {df_raw.shape} | Fraud rate: {df_raw['is_fraud'].mean()*100:.2f}% ({df_raw['is_fraud'].sum()} fraud txns)")
    print(f"Exact duplicates injected: {df_raw.duplicated().sum()}")
    print(f"Total missing cells: {int(df_raw.isna().sum().sum())}")
    return df_raw


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    generate_dataset(project_root / "data" / "raw" / "banking_transactions_raw.csv")
