"""
End-to-End Banking Fraud Detection Pipeline.

Stages:
1. Data Loading & Quality Audit
2. Data Cleaning & Feature Engineering
3. Exploratory Data Analysis (EDA) & Statistical Summary
4. Publication-Quality Visualizations (Matplotlib / Seaborn)
5. Prediction Models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting)
6. Model Evaluation, Artifact Saving & Standalone Interactive HTML Dashboard Generation
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Styling
sns.set_theme(style="whitegrid", context="notebook")
PALETTE_FRAUD = {"Legitimate": "#2563EB", "Fraud": "#DC2626"}
PRIMARY_BLUE = "#1E40AF"
ACCENT_RED = "#DC2626"
ACCENT_TEAL = "#0D9488"
ACCENT_AMBER = "#D97706"
SLATE = "#334155"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "banking_transactions_raw.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "banking_transactions_cleaned.csv"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"


def clean_currency_value(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    cleaned = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def normalize_category(series: pd.Series, special_map: dict[str, str] | None = None) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    cleaned = cleaned.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    mask = cleaned.notna()
    cleaned.loc[mask] = cleaned.loc[mask].str.title()
    if special_map:
        cleaned = cleaned.replace(special_map)
    return cleaned


def run_data_cleaning(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("\n" + "=" * 70)
    print("STAGE 1: DATA AUDIT & CLEANING")
    print("=" * 70)

    raw_rows, raw_cols = df_raw.shape
    raw_missing_total = int(df_raw.isna().sum().sum())
    raw_missing_by_col = {k: int(v) for k, v in df_raw.isna().sum().items() if v > 0}
    raw_duplicates = int(df_raw.duplicated().sum())

    df = df_raw.copy()

    # 1. Remove exact duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    dups_removed = raw_rows - len(df)

    # 2. Parse timestamp & remove invalid dates
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts = int(df["timestamp"].isna().sum())
    if invalid_ts > 0:
        df = df.dropna(subset=["timestamp"]).reset_index(drop=True)

    # 3. Clean 'amount' column (strip $, commas, count negatives & corrupt outliers)
    currency_formatted_count = int(df["amount"].astype(str).str.contains(r"\$|,", regex=True, na=False).sum())
    df["amount"] = df["amount"].apply(clean_currency_value)
    negative_amount_count = int((df["amount"] < 0).sum())
    df.loc[df["amount"] < 0, "amount"] = df.loc[df["amount"] < 0, "amount"].abs()
    missing_amount_imputed = int(df["amount"].isna().sum())

    # Cap extreme corrupt outliers using 99.9th percentile domain rule (bank txn cap review)
    upper_cap = float(df["amount"].quantile(0.9985))
    extreme_outliers_capped = int((df["amount"] > upper_cap).sum())
    df["amount"] = df["amount"].clip(upper=round(upper_cap, 2))

    # Impute missing amount using median of avg_amount_30d * 1.1 or overall median
    median_amount = float(df["amount"].median())
    df["amount"] = df["amount"].fillna(round(median_amount, 2))

    # 4. Standardize categorical whitespace & casing
    special_txn_map = {
        "Pos": "POS",
        "Atm": "ATM",
        "Upi/Instant": "UPI/Instant",
    }
    special_country_map = {"Usa": "USA", "Uk": "UK", "Uae": "UAE"}
    special_device_map = {
        "Mobile Ios": "Mobile iOS",
        "Pos Terminal": "POS Terminal",
        "Atm Machine": "ATM Machine",
    }

    df["transaction_type"] = normalize_category(df["transaction_type"], special_txn_map)
    df["merchant_category"] = normalize_category(df["merchant_category"])
    df["channel"] = normalize_category(df["channel"], {"Branch/Atm": "Branch/ATM"})
    df["card_type"] = normalize_category(df["card_type"])
    df["country"] = normalize_category(df["country"], special_country_map)
    df["device_type"] = normalize_category(df["device_type"], special_device_map)

    # 5. Fix impossible customer ages (< 18 or > 100 -> NaN -> median)
    invalid_ages = int(((df["customer_age"] < 18) | (df["customer_age"] > 100)).sum())
    df.loc[(df["customer_age"] < 18) | (df["customer_age"] > 100), "customer_age"] = np.nan

    # 6. Impute missing numeric values with median
    num_impute_cols = ["customer_age", "distance_from_home_km", "account_balance"]
    imputed_counts = {}
    for col in num_impute_cols:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            fill_val = float(df[col].median())
            df[col] = df[col].fillna(round(fill_val, 2))
            imputed_counts[col] = {"count": cnt, "strategy": "median", "fill_value": round(fill_val, 2)}

    # 7. Impute missing categorical values with mode
    cat_impute_cols = ["merchant_category", "device_type", "country"]
    for col in cat_impute_cols:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            fill_val = str(df[col].mode().iloc[0])
            df[col] = df[col].fillna(fill_val)
            imputed_counts[col] = {"count": cnt, "strategy": "mode", "fill_value": fill_val}

    # 8. Feature Engineering
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["month"] = df["timestamp"].dt.month
    df["month_name"] = df["timestamp"].dt.strftime("%Y-%m")
    df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
    df["is_late_night"] = df["hour"].isin([0, 1, 2, 3, 4]).astype(int)
    df["amount_to_avg_ratio"] = np.round(df["amount"] / np.maximum(df["avg_amount_30d"], 1.0), 3)
    df["amount_to_balance_ratio"] = np.round(df["amount"] / np.maximum(df["account_balance"], 1.0), 4)
    df["high_risk_country"] = df["country"].isin(["Nigeria", "Russia", "Brazil"]).astype(int)
    df["high_risk_merchant"] = df["merchant_category"].isin(["Crypto/Exchange", "Luxury Goods", "Electronics", "Gaming"]).astype(int)
    df["risk_label"] = df["is_fraud"].map({0: "Legitimate", 1: "Fraud"})
    df["customer_age"] = df["customer_age"].round().astype(int)
    df["amount"] = df["amount"].round(2)

    df = df.sort_values("timestamp").reset_index(drop=True)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    report = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "raw_missing_total": raw_missing_total,
        "raw_missing_by_col": raw_missing_by_col,
        "raw_duplicates": raw_duplicates,
        "duplicates_removed": dups_removed,
        "invalid_timestamps_removed": invalid_ts,
        "currency_strings_cleaned": currency_formatted_count,
        "negative_amounts_corrected": negative_amount_count,
        "missing_amounts_imputed": missing_amount_imputed,
        "extreme_outliers_capped": extreme_outliers_capped,
        "amount_upper_cap": round(upper_cap, 2),
        "invalid_ages_corrected": invalid_ages,
        "imputation_details": imputed_counts,
        "clean_rows": len(df),
        "clean_cols": df.shape[1],
        "clean_missing_total": int(df.isna().sum().sum()),
        "clean_duplicates": int(df.duplicated().sum()),
        "fraud_count": int(df["is_fraud"].sum()),
        "legit_count": int((df["is_fraud"] == 0).sum()),
        "fraud_rate_pct": round(float(df["is_fraud"].mean() * 100), 2),
    }

    print(f"Raw dataset shape:        {raw_rows:,} rows x {raw_cols} cols")
    print(f"Duplicates removed:       {dups_removed:,}")
    print(f"Currency strings parsed:  {currency_formatted_count:,}")
    print(f"Negative amounts fixed:   {negative_amount_count:,}")
    print(f"Extreme outliers capped:  {extreme_outliers_capped:,} (cap = ${upper_cap:,.2f})")
    print(f"Invalid ages corrected:   {invalid_ages:,}")
    print(f"Missing cells before:     {raw_missing_total:,} -> after: {report['clean_missing_total']}")
    print(f"Cleaned dataset shape:    {len(df):,} rows x {df.shape[1]} cols")
    print(f"Fraud rate:               {report['fraud_rate_pct']:.2f}% ({report['fraud_count']:,} fraud / {report['legit_count']:,} legit)")
    print(f"Saved cleaned dataset to: {CLEAN_PATH}")

    with open(OUTPUTS_DIR / "data_cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return df, report


def run_eda(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 70)
    print("STAGE 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)

    fraud_df = df[df["is_fraud"] == 1]
    legit_df = df[df["is_fraud"] == 0]

    by_cat = (
        df.groupby("merchant_category")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"), total_amount=("amount", "sum"))
        .assign(fraud_rate=lambda x: np.round(x["fraud"] / x["total"] * 100, 2))
        .sort_values("fraud_rate", ascending=False)
    )
    by_type = (
        df.groupby("transaction_type")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"), avg_amount=("amount", "mean"))
        .assign(fraud_rate=lambda x: np.round(x["fraud"] / x["total"] * 100, 2))
        .sort_values("fraud_rate", ascending=False)
    )
    by_country = (
        df.groupby("country")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .assign(fraud_rate=lambda x: np.round(x["fraud"] / x["total"] * 100, 2))
        .sort_values("fraud_rate", ascending=False)
    )

    summary = {
        "total_transactions": int(len(df)),
        "total_volume_usd": round(float(df["amount"].sum()), 2),
        "fraud_volume_usd": round(float(fraud_df["amount"].sum()), 2),
        "fraud_volume_share_pct": round(float(fraud_df["amount"].sum() / df["amount"].sum() * 100), 2),
        "avg_amount_fraud": round(float(fraud_df["amount"].mean()), 2),
        "avg_amount_legit": round(float(legit_df["amount"].mean()), 2),
        "median_amount_fraud": round(float(fraud_df["amount"].median()), 2),
        "median_amount_legit": round(float(legit_df["amount"].median()), 2),
        "international_fraud_rate_pct": round(float(df[df["is_international"] == 1]["is_fraud"].mean() * 100), 2),
        "domestic_fraud_rate_pct": round(float(df[df["is_international"] == 0]["is_fraud"].mean() * 100), 2),
        "new_device_fraud_rate_pct": round(float(df[df["is_new_device"] == 1]["is_fraud"].mean() * 100), 2),
        "known_device_fraud_rate_pct": round(float(df[df["is_new_device"] == 0]["is_fraud"].mean() * 100), 2),
        "late_night_fraud_rate_pct": round(float(df[df["is_late_night"] == 1]["is_fraud"].mean() * 100), 2),
        "daytime_fraud_rate_pct": round(float(df[df["is_late_night"] == 0]["is_fraud"].mean() * 100), 2),
        "top_risk_merchant": str(by_cat.index[0]),
        "top_risk_merchant_rate_pct": float(by_cat["fraud_rate"].iloc[0]),
        "top_risk_type": str(by_type.index[0]),
        "top_risk_type_rate_pct": float(by_type["fraud_rate"].iloc[0]),
        "top_risk_country": str(by_country.index[0]),
        "top_risk_country_rate_pct": float(by_country["fraud_rate"].iloc[0]),
        "by_merchant_category": by_cat.reset_index().to_dict(orient="records"),
        "by_transaction_type": by_type.reset_index().round(2).to_dict(orient="records"),
        "by_country": by_country.reset_index().to_dict(orient="records"),
    }

    print(f"Total volume:             ${summary['total_volume_usd']:,.2f}")
    print(f"Fraud volume at risk:     ${summary['fraud_volume_usd']:,.2f} ({summary['fraud_volume_share_pct']:.2f}% of total $)")
    print(f"Mean amount (Fraud/Legit): ${summary['avg_amount_fraud']:,.2f} vs ${summary['avg_amount_legit']:,.2f}")
    print(f"International vs Domestic: {summary['international_fraud_rate_pct']:.2f}% vs {summary['domestic_fraud_rate_pct']:.2f}%")
    print(f"New vs Known Device:       {summary['new_device_fraud_rate_pct']:.2f}% vs {summary['known_device_fraud_rate_pct']:.2f}%")
    print(f"Late-night vs Daytime:     {summary['late_night_fraud_rate_pct']:.2f}% vs {summary['daytime_fraud_rate_pct']:.2f}%")
    print(f"Highest risk merchant:     {summary['top_risk_merchant']} ({summary['top_risk_merchant_rate_pct']:.2f}%)")
    print(f"Highest risk txn type:     {summary['top_risk_type']} ({summary['top_risk_type_rate_pct']:.2f}%)")
    print(f"Highest risk country:      {summary['top_risk_country']} ({summary['top_risk_country_rate_pct']:.2f}%)")

    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def generate_charts(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("STAGE 3: GENERATING VISUALIZATIONS")
    print("=" * 70)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Chart 1: Class Distribution (Count & Financial Volume)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts = df["risk_label"].value_counts().reindex(["Legitimate", "Fraud"])
    colors = [PALETTE_FRAUD[k] for k in counts.index]
    bars = axes[0].bar(counts.index, counts.values, color=colors, width=0.55, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Transaction Count by Class", fontsize=13, fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Transactions")
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + len(df) * 0.015, f"{val:,}\n({pct:.2f}%)", ha="center", va="bottom", fontweight="bold")
    axes[0].set_ylim(0, counts.max() * 1.18)

    vol = df.groupby("risk_label")["amount"].sum().reindex(["Legitimate", "Fraud"])
    bars2 = axes[1].bar(vol.index, vol.values / 1e6, color=colors, width=0.55, edgecolor="white", linewidth=1.5)
    axes[1].set_title("Transaction Dollar Volume by Class", fontsize=13, fontweight="bold", pad=12)
    axes[1].set_ylabel("Total Volume ($ Millions)")
    for bar, val in zip(bars2, vol.values):
        pct = val / vol.sum() * 100
        axes[1].text(bar.get_x() + bar.get_width() / 2, (val / 1e6) + (vol.max() / 1e6) * 0.015, f"${val/1e6:.2f}M\n({pct:.2f}%)", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylim(0, (vol.max() / 1e6) * 1.18)

    fig.suptitle("Class Imbalance: Count vs. Financial Exposure", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "01_class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Amount Distribution (Log Scale & Boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, color in PALETTE_FRAUD.items():
        subset = df[df["risk_label"] == label]["amount"]
        sns.kdeplot(np.log10(subset + 1), ax=axes[0], label=label, fill=True, alpha=0.35, linewidth=2.2, color=color)
    axes[0].set_title("Log10(Amount) Density: Fraud vs. Legitimate", fontsize=13, fontweight="bold", pad=10)
    axes[0].set_xlabel("log10(Transaction Amount + 1)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(data=df, x="risk_label", y="amount", order=["Legitimate", "Fraud"], palette=PALETTE_FRAUD, hue="risk_label", legend=False, ax=axes[1], showfliers=False)
    axes[1].set_title("Transaction Amount Distribution (Outliers Hidden)", fontsize=13, fontweight="bold", pad=10)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Amount ($)")
    for idx, label in enumerate(["Legitimate", "Fraud"]):
        med = df[df["risk_label"] == label]["amount"].median()
        axes[1].text(idx, med + 18, f"Median: ${med:,.0f}", ha="center", fontsize=10, fontweight="bold", color=SLATE)
    fig.suptitle("Fraudulent Transactions Skew Substantially Higher in Value", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "02_amount_distribution_by_fraud.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Fraud Rate by Merchant Category & Transaction Type
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    cat_rate = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=True) * 100
    bar_colors = [ACCENT_RED if v >= cat_rate.mean() else PRIMARY_BLUE for v in cat_rate.values]
    axes[0].barh(cat_rate.index, cat_rate.values, color=bar_colors)
    axes[0].axvline(df["is_fraud"].mean() * 100, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Overall Avg ({df['is_fraud'].mean()*100:.2f}%)")
    for i, v in enumerate(cat_rate.values):
        axes[0].text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[0].set_title("Fraud Rate by Merchant Category", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Fraud Rate (%)")
    axes[0].set_xlim(0, cat_rate.max() * 1.2)
    axes[0].legend(loc="lower right")

    type_rate = df.groupby("transaction_type")["is_fraud"].mean().sort_values(ascending=True) * 100
    bar_colors2 = [ACCENT_RED if v >= type_rate.mean() else ACCENT_TEAL for v in type_rate.values]
    axes[1].barh(type_rate.index, type_rate.values, color=bar_colors2)
    axes[1].axvline(df["is_fraud"].mean() * 100, color="#0F172A", linestyle="--", linewidth=1.3, label=f"Overall Avg ({df['is_fraud'].mean()*100:.2f}%)")
    for i, v in enumerate(type_rate.values):
        axes[1].text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Fraud Rate by Transaction Type", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Fraud Rate (%)")
    axes[1].set_xlim(0, type_rate.max() * 1.2)
    axes[1].legend(loc="lower right")

    fig.suptitle("High-Risk Merchant Categories & Payment Channels", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "03_fraud_rate_by_category_channel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 4: Temporal Patterns (Hourly Fraud Rate & Monthly Trend)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    hourly = df.groupby("hour").agg(txns=("is_fraud", "count"), fraud_rate=("is_fraud", "mean"))
    hourly["fraud_rate"] *= 100
    ax_twin = axes[0].twinx()
    axes[0].bar(hourly.index, hourly["txns"], color="#CBD5E1", alpha=0.8, label="Total Transactions")
    ax_twin.plot(hourly.index, hourly["fraud_rate"], color=ACCENT_RED, marker="o", linewidth=2.4, label="Fraud Rate (%)")
    axes[0].set_title("Hourly Transaction Volume vs. Fraud Rate", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Total Transactions")
    ax_twin.set_ylabel("Fraud Rate (%)", color=ACCENT_RED)
    axes[0].set_xticks(range(0, 24, 2))
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    monthly = df.groupby("month_name").agg(fraud=("is_fraud", "sum"), rate=("is_fraud", "mean"))
    monthly["rate"] *= 100
    axes[1].plot(range(len(monthly)), monthly["rate"], marker="s", color=PRIMARY_BLUE, linewidth=2.5, label="Monthly Fraud Rate (%)")
    axes[1].fill_between(range(len(monthly)), monthly["rate"], alpha=0.12, color=PRIMARY_BLUE)
    axes[1].set_xticks(range(len(monthly)))
    axes[1].set_xticklabels([m[-2:] for m in monthly.index])
    axes[1].set_title("Monthly Fraud Rate Trend (2025)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Month (01-12)")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_ylim(0, monthly["rate"].max() * 1.35)
    for i, r in enumerate(monthly["rate"]):
        axes[1].text(i, r + 0.15, f"{r:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("Temporal Fraud Patterns: Overnight Risk Spike & Monthly Trend", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "04_temporal_fraud_patterns.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 5: Geography & Device Risk Signals
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ctry = df.groupby("country")["is_fraud"].mean().sort_values(ascending=True) * 100
    colors_c = [ACCENT_RED if v > 8 else (ACCENT_AMBER if v > 4 else PRIMARY_BLUE) for v in ctry.values]
    axes[0].barh(ctry.index, ctry.values, color=colors_c)
    for i, v in enumerate(ctry.values):
        axes[0].text(v + 0.25, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[0].set_title("Fraud Rate by Transaction Country", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Fraud Rate (%)")
    axes[0].set_xlim(0, ctry.max() * 1.2)

    risk_factors = pd.DataFrame({
        "Factor": [
            "Domestic", "International",
            "Known Device", "New Device",
            "0 Failed PINs", "2+ Failed PINs",
            "Daytime (5-23h)", "Late Night (0-4h)",
        ],
        "Fraud Rate (%)": [
            df[df["is_international"] == 0]["is_fraud"].mean() * 100,
            df[df["is_international"] == 1]["is_fraud"].mean() * 100,
            df[df["is_new_device"] == 0]["is_fraud"].mean() * 100,
            df[df["is_new_device"] == 1]["is_fraud"].mean() * 100,
            df[df["failed_pin_attempts"] == 0]["is_fraud"].mean() * 100,
            df[df["failed_pin_attempts"] >= 2]["is_fraud"].mean() * 100,
            df[df["is_late_night"] == 0]["is_fraud"].mean() * 100,
            df[df["is_late_night"] == 1]["is_fraud"].mean() * 100,
        ],
        "Group": ["Normal", "Risk"] * 4,
    })
    sns.barplot(data=risk_factors, y="Factor", x="Fraud Rate (%)", hue="Group", palette={"Normal": PRIMARY_BLUE, "Risk": ACCENT_RED}, dodge=False, ax=axes[1])
    for i, v in enumerate(risk_factors["Fraud Rate (%)"]):
        axes[1].text(v + 0.25, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Fraud Rate Comparison by Key Risk Signal", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, risk_factors["Fraud Rate (%)"].max() * 1.22)

    fig.suptitle("Geographic, Device & Behavioral Fraud Risk Signals", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "05_geo_device_risk_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 6: Correlation Heatmap
    num_cols = [
        "amount", "avg_amount_30d", "amount_to_avg_ratio", "customer_age",
        "account_tenure_months", "distance_from_home_km", "transactions_last_24h",
        "failed_pin_attempts", "is_international", "is_new_device", "is_late_night",
        "high_risk_country", "high_risk_merchant", "is_fraud",
    ]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.75, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Matrix of Engineered Banking & Fraud Features", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "06_correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 6 EDA charts to {CHARTS_DIR}")


def train_and_evaluate_models(df: pd.DataFrame) -> tuple[pd.DataFrame, str, dict]:
    print("\n" + "=" * 70)
    print("STAGE 4: PREDICTION MODELS & EVALUATION")
    print("=" * 70)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols_num = [
        "amount", "avg_amount_30d", "amount_to_avg_ratio", "amount_to_balance_ratio",
        "customer_age", "account_tenure_months", "account_balance",
        "distance_from_home_km", "transactions_last_24h", "failed_pin_attempts",
        "hour", "is_weekend", "is_late_night", "is_international",
        "is_new_device", "high_risk_country", "high_risk_merchant",
    ]
    feature_cols_cat = ["transaction_type", "merchant_category", "channel", "card_type", "country", "device_type"]

    X = df[feature_cols_num + feature_cols_cat]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), feature_cols_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), feature_cols_cat),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=20, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=14, min_samples_leaf=6, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.06, max_depth=4, random_state=42
        ),
    }

    results = []
    fitted_pipes = {}
    roc_data = {}
    pr_data = {}
    cm_data = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "ROC-AUC": round(float(roc_auc), 4),
            "PR-AUC": round(float(pr_auc), 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)
        pr_data[name] = (r_curve, p_curve, pr_auc)
        cm_data[name] = confusion_matrix(y_test, y_pred)
        fitted_pipes[name] = pipe

        print(f"{name:22s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    results_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    # Pick best model by ROC-AUC + F1 composite (here top F1-Score, breaking ties with ROC-AUC)
    best_model_name = results_df.sort_values(["ROC-AUC", "F1-Score"], ascending=False).iloc[0]["Model"]
    best_pipe = fitted_pipes[best_model_name]
    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")
    print(f"\nBest Model Selected (ROC-AUC & F1): {best_model_name} -> saved to {MODELS_DIR / 'best_model.joblib'}")

    # Save metadata for dashboard live inference
    meta = {
        "best_model_name": best_model_name,
        "feature_cols_num": feature_cols_num,
        "feature_cols_cat": feature_cols_cat,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Chart 7: ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    curve_colors = {
        "Logistic Regression": "#64748B",
        "Decision Tree": "#D97706",
        "Random Forest": "#0D9488",
        "Gradient Boosting": "#DC2626",
    }
    for name in models.keys():
        fpr, tpr, auc_val = roc_data[name]
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2.3, color=curve_colors[name])
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (0.500)")
    axes[0].set_title("ROC Curves Comparison", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=9)

    baseline_pr = y_test.mean()
    for name in models.keys():
        r_curve, p_curve, ap_val = pr_data[name]
        axes[1].plot(r_curve, p_curve, label=f"{name} (AP = {ap_val:.3f})", linewidth=2.3, color=curve_colors[name])
    axes[1].axhline(baseline_pr, color="k", linestyle="--", linewidth=1, label=f"Baseline ({baseline_pr:.3f})")
    axes[1].set_title("Precision-Recall Curves Comparison", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.suptitle("Model Discrimination Performance on Held-Out Test Set (25%)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "07_model_comparison_roc_pr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 8: Confusion Matrices (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name in zip(axes.flat, models.keys()):
        cm = cm_data[name]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["Actual Legit", "Actual Fraud"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        row = results_df[results_df["Model"] == name].iloc[0]
        ax.set_title(f"{name}\nF1={row['F1-Score']:.3f} | Recall={row['Recall']:.3f} | Prec={row['Precision']:.3f}", fontsize=11, fontweight="bold")
    fig.suptitle("Confusion Matrices Across All 4 Models", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "08_confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 9: Feature Importance (from best tree-based model)
    tree_name = best_model_name if hasattr(best_pipe.named_steps["clf"], "feature_importances_") else "Random Forest"
    tree_pipe = fitted_pipes[tree_name]
    ohe = tree_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    feature_names = feature_cols_num + list(ohe.get_feature_names_out(feature_cols_cat))
    importances = tree_pipe.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    top_fi = fi_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    bars = ax.barh(top_fi["Feature"], top_fi["Importance"], color=PRIMARY_BLUE)
    for bar, val in zip(bars, top_fi["Importance"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.set_title(f"Top 15 Most Influential Fraud Predictors ({tree_name})", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Feature Importance")
    ax.set_xlim(0, top_fi["Importance"].max() * 1.18)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "09_feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Save test predictions sample for dashboard inspection
    test_preview = X_test.copy()
    test_preview["actual_fraud"] = y_test.values
    test_preview["fraud_probability"] = np.round(best_pipe.predict_proba(X_test)[:, 1], 4)
    test_preview["predicted_fraud"] = best_pipe.predict(X_test)
    test_preview.sort_values("fraud_probability", ascending=False).head(250).to_csv(OUTPUTS_DIR / "high_risk_alerts_sample.csv", index=False)

    return results_df, best_model_name, {
        "confusion_matrices": {k: v.tolist() for k, v in cm_data.items()},
        "roc_auc": {k: round(float(v[2]), 4) for k, v in roc_data.items()},
        "pr_auc": {k: round(float(v[2]), 4) for k, v in pr_data.items()},
        "feature_importance_top12": fi_df.head(12).round(4).to_dict(orient="records"),
    }


def build_static_html_dashboard(
    df: pd.DataFrame,
    cleaning_report: dict,
    eda_summary: dict,
    results_df: pd.DataFrame,
    best_model_name: str,
    model_extras: dict,
) -> None:
    print("\n" + "=" * 70)
    print("STAGE 5: BUILDING STANDALONE INTERACTIVE HTML DASHBOARD")
    print("=" * 70)
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare compact JSON data for Chart.js / SVG interactive dashboard (works 100% offline with inline SVG/CSS + optional Plotly)
    hourly_stats = df.groupby("hour").agg(txns=("is_fraud", "count"), fraud=("is_fraud", "sum")).reset_index()
    hourly_stats["rate"] = np.round(hourly_stats["fraud"] / hourly_stats["txns"] * 100, 2)

    monthly_stats = df.groupby("month_name").agg(txns=("is_fraud", "count"), fraud=("is_fraud", "sum"), volume=("amount", "sum")).reset_index()
    monthly_stats["rate"] = np.round(monthly_stats["fraud"] / monthly_stats["txns"] * 100, 2)

    cat_stats = df.groupby("merchant_category").agg(txns=("is_fraud", "count"), fraud=("is_fraud", "sum")).reset_index()
    cat_stats["rate"] = np.round(cat_stats["fraud"] / cat_stats["txns"] * 100, 2)
    cat_stats = cat_stats.sort_values("rate", ascending=False)

    type_stats = df.groupby("transaction_type").agg(txns=("is_fraud", "count"), fraud=("is_fraud", "sum")).reset_index()
    type_stats["rate"] = np.round(type_stats["fraud"] / type_stats["txns"] * 100, 2)
    type_stats = type_stats.sort_values("rate", ascending=False)

    ctry_stats = df.groupby("country").agg(txns=("is_fraud", "count"), fraud=("is_fraud", "sum")).reset_index()
    ctry_stats["rate"] = np.round(ctry_stats["fraud"] / ctry_stats["txns"] * 100, 2)
    ctry_stats = ctry_stats.sort_values("rate", ascending=False)

    alerts = pd.read_csv(OUTPUTS_DIR / "high_risk_alerts_sample.csv").head(12)

    payload = {
        "kpis": {
            "total_txns": eda_summary["total_transactions"],
            "fraud_count": cleaning_report["fraud_count"],
            "fraud_rate": cleaning_report["fraud_rate_pct"],
            "total_volume": eda_summary["total_volume_usd"],
            "fraud_volume": eda_summary["fraud_volume_usd"],
            "best_model": best_model_name,
            "best_roc_auc": float(results_df[results_df["Model"] == best_model_name]["ROC-AUC"].iloc[0]),
            "best_f1": float(results_df[results_df["Model"] == best_model_name]["F1-Score"].iloc[0]),
        },
        "cleaning": cleaning_report,
        "hourly": hourly_stats.to_dict(orient="records"),
        "monthly": monthly_stats.round(2).to_dict(orient="records"),
        "categories": cat_stats.to_dict(orient="records"),
        "types": type_stats.to_dict(orient="records"),
        "countries": ctry_stats.to_dict(orient="records"),
        "models": results_df.to_dict(orient="records"),
        "feature_importance": model_extras["feature_importance_top12"],
        "alerts": alerts[[
            "amount", "transaction_type", "merchant_category", "country",
            "is_international", "is_new_device", "failed_pin_attempts",
            "fraud_probability", "actual_fraud", "predicted_fraud"
        ]].to_dict(orient="records"),
    }

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Banking Fraud Detection Dashboard</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #111c33;
    --card: #16223d;
    --border: #263554;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --blue: #3b82f6;
    --cyan: #14b8a6;
    --red: #ef4444;
    --amber: #f59e0b;
    --green: #22c55e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
    color: var(--text);
    line-height: 1.5;
    padding: 24px 28px 40px;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }}
  .brand h1 {{ font-size: 24px; font-weight: 700; letter-spacing: -0.3px; }}
  .brand p {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}
  .badge {{
    background: rgba(59,130,246,0.16);
    border: 1px solid rgba(59,130,246,0.45);
    color: #93c5fd;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); font-weight: 600; }}
  .kpi .value {{ font-size: 25px; font-weight: 800; margin-top: 6px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .kpi.red .value {{ color: #f87171; }}
  .kpi.blue .value {{ color: #60a5fa; }}
  .kpi.teal .value {{ color: #2dd4bf; }}
  .kpi.amber .value {{ color: #fbbf24; }}
  .kpi.green .value {{ color: #4ade80; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 18px;
  }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
  }}
  .panel h2 {{
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .panel .hint {{ font-size: 12px; color: var(--muted); margin-bottom: 14px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 140px 1fr 64px;
    align-items: center;
    gap: 10px;
    margin-bottom: 9px;
    font-size: 12.5px;
  }}
  .bar-track {{
    background: #0b1324;
    border-radius: 6px;
    height: 18px;
    overflow: hidden;
    border: 1px solid #1e2d4a;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 5px;
    transition: width 0.4s ease;
  }}
  .bar-val {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }}
  tr.best-row {{ background: rgba(20,184,166,0.12); }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
  }}
  .pill-high {{ background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
  .pill-ok {{ background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }}
  .svg-wrap {{ width: 100%; overflow: hidden; }}
  .section-title {{ font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #60a5fa; font-weight: 700; margin: 22px 0 10px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Banking Fraud Detection & Risk Analytics</h1>
      <p>End-to-End Data Science Project &bull; Cleaning, EDA, Prediction Models & Interactive Risk Monitoring</p>
    </div>
    <span class="badge">Dataset: 2025 Banking Transactions (n = {len(df):,})</span>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <div class="section-title">Risk Distribution & Behavioral Patterns</div>
  <div class="grid-2">
    <div class="panel">
      <h2>Fraud Rate by Merchant Category</h2>
      <div class="hint">Red bars exceed overall average fraud rate ({cleaning_report['fraud_rate_pct']:.2f}%)</div>
      <div id="cat-bars"></div>
    </div>
    <div class="panel">
      <h2>Fraud Rate by Country & Channel Risk</h2>
      <div class="hint">Cross-border high-risk jurisdictions show elevated exposure</div>
      <div id="country-bars"></div>
      <div style="margin-top:16px; padding-top:12px; border-top:1px solid var(--border);">
        <h2 style="margin-bottom:8px;">Fraud Rate by Transaction Type</h2>
        <div id="type-bars"></div>
      </div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2>Hourly Fraud Rate Pattern (00:00 &ndash; 23:00)</h2>
      <div class="hint">Late-night hours (00:00&ndash;04:00) exhibit markedly higher fraud rates</div>
      <div class="svg-wrap" id="hourly-chart"></div>
    </div>
    <div class="panel">
      <h2>Monthly Fraud Rate Trend (2025)</h2>
      <div class="hint">Consistent seasonal monitoring across all 12 months</div>
      <div class="svg-wrap" id="monthly-chart"></div>
    </div>
  </div>

  <div class="section-title">Prediction Models & Feature Importance</div>
  <div class="grid-2">
    <div class="panel">
      <h2>Model Performance Comparison (25% Held-Out Test Set)</h2>
      <div class="hint">Best model selected: <strong style="color:#2dd4bf;">{best_model_name}</strong></div>
      <table id="model-table"></table>
    </div>
    <div class="panel">
      <h2>Top Fraud Risk Predictors (Feature Importance)</h2>
      <div class="hint">Relative importance scores driving model risk scoring</div>
      <div id="fi-bars"></div>
    </div>
  </div>

  <div class="section-title">Flagged High-Risk Transactions (Model Alerts Sample)</div>
  <div class="panel">
    <h2>Top Scored Transactions by {best_model_name}</h2>
    <div class="hint">Highest predicted fraud probabilities from held-out evaluation set</div>
    <table id="alerts-table"></table>
  </div>

  <footer>
    Banking Fraud Detection Analytics Project &bull; Built with Python, scikit-learn, Matplotlib, Seaborn &amp; Streamlit
  </footer>

<script>
const DATA = {json.dumps(payload)};

function fmtUSD(v) {{
  return "$" + Number(v).toLocaleString("en-US", {{ maximumFractionDigits: 0 }});
}}

// KPIs
const k = DATA.kpis;
document.getElementById("kpi-grid").innerHTML = `
  <div class="kpi blue"><div class="label">Clean Transactions</div><div class="value">${{k.total_txns.toLocaleString()}}</div><div class="sub">${{DATA.cleaning.duplicates_removed}} duplicates removed</div></div>
  <div class="kpi red"><div class="label">Detected Fraud Cases</div><div class="value">${{k.fraud_count.toLocaleString()}}</div><div class="sub">Fraud rate: ${{k.fraud_rate}}%</div></div>
  <div class="kpi amber"><div class="label">Fraud Exposure ($)</div><div class="value">${{fmtUSD(k.fraud_volume)}}</div><div class="sub">of ${{fmtUSD(k.total_volume)}} total</div></div>
  <div class="kpi teal"><div class="label">Best ROC-AUC</div><div class="value">${{k.best_roc_auc.toFixed(3)}}</div><div class="sub">${{k.best_model}}</div></div>
  <div class="kpi green"><div class="label">Selected Model F1</div><div class="value">${{k.best_f1.toFixed(3)}}</div><div class="sub">${{k.best_model}}</div></div>
`;

function renderBars(elId, rows, labelKey, valKey, maxVal, colorFn, suffix) {{
  const el = document.getElementById(elId);
  el.innerHTML = rows.map(r => {{
    const pct = Math.min(100, (r[valKey] / maxVal) * 100);
    return `<div class="bar-row">
      <div style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${{r[labelKey]}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%; background:${{colorFn(r[valKey])}};"></div></div>
      <div class="bar-val">${{Number(r[valKey]).toFixed(suffix === "%" ? 1 : 3)}}${{suffix}}</div>
    </div>`;
  }}).join("");
}}

const avgRate = k.fraud_rate;
renderBars("cat-bars", DATA.categories, "merchant_category", "rate", Math.max(...DATA.categories.map(d => d.rate)) * 1.1, v => v > avgRate ? "#ef4444" : "#3b82f6", "%");
renderBars("country-bars", DATA.countries, "country", "rate", Math.max(...DATA.countries.map(d => d.rate)) * 1.1, v => v > 10 ? "#ef4444" : (v > avgRate ? "#f59e0b" : "#14b8a6"), "%");
renderBars("type-bars", DATA.types, "transaction_type", "rate", Math.max(...DATA.types.map(d => d.rate)) * 1.1, v => v > avgRate ? "#ef4444" : "#3b82f6", "%");
renderBars("fi-bars", DATA.feature_importance.slice(0, 10), "Feature", "Importance", Math.max(...DATA.feature_importance.map(d => d.Importance)) * 1.08, () => "#3b82f6", "");

function renderLineChart(elId, data, xKey, yKey, color, isBar=false) {{
  const W = 580, H = 220, padL = 42, padR = 16, padT = 18, padB = 34;
  const maxY = Math.max(...data.map(d => d[yKey])) * 1.2;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xStep = plotW / Math.max(1, data.length - 1);
  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const yVal = (maxY / 4) * i;
    const y = padT + plotH - (yVal / maxY) * plotH;
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#263554" stroke-dasharray="3 3"/>`;
    grid += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" fill="#94a3b8" font-size="10">${{yVal.toFixed(1)}}%</text>`;
  }}
  let series = "";
  if (isBar) {{
    const bw = Math.max(10, plotW / data.length - 6);
    series = data.map((d, i) => {{
      const x = padL + i * (plotW / data.length) + 3;
      const bh = (d[yKey] / maxY) * plotH;
      const y = padT + plotH - bh;
      const fill = (i <= 4) ? "#ef4444" : "#3b82f6";
      const lbl = (i % 2 === 0) ? `<text x="${{x+bw/2}}" y="${{H-12}}" text-anchor="middle" fill="#94a3b8" font-size="10">${{String(d[xKey]).padStart(2,"0")}}</text>` : "";
      return `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{bh}}" rx="3" fill="${{fill}}" opacity="0.9"/>${{lbl}}`;
    }}).join("");
  }} else {{
    const pts = data.map((d, i) => [padL + i * xStep, padT + plotH - (d[yKey] / maxY) * plotH]);
    const pathD = pts.map((p, i) => (i === 0 ? "M" : "L") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
    const areaD = pathD + ` L${{pts[pts.length-1][0]}},${{padT+plotH}} L${{pts[0][0]}},${{padT+plotH}} Z`;
    const dots = pts.map((p, i) => `<circle cx="${{p[0]}}" cy="${{p[1]}}" r="4" fill="${{color}}" stroke="#0f172a" stroke-width="1.5"/>
      <text x="${{p[0]}}" y="${{H-12}}" text-anchor="middle" fill="#94a3b8" font-size="10">${{String(data[i][xKey]).slice(-2)}}</text>
      <text x="${{p[0]}}" y="${{p[1]-8}}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-weight="600">${{data[i][yKey].toFixed(1)}}</text>`).join("");
    series = `<path d="${{areaD}}" fill="${{color}}" opacity="0.16"/><path d="${{pathD}}" fill="none" stroke="${{color}}" stroke-width="2.5"/>${{dots}}`;
  }}
  document.getElementById(elId).innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">${{grid}}${{series}}</svg>`;
}}

renderLineChart("hourly-chart", DATA.hourly, "hour", "rate", "#ef4444", true);
renderLineChart("monthly-chart", DATA.monthly, "month_name", "rate", "#14b8a6", false);

// Model Comparison Table
document.getElementById("model-table").innerHTML = `
  <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
  <tbody>
    ${{DATA.models.map(m => `
      <tr class="${{m.Model === k.best_model ? "best-row" : ""}}">
        <td><strong>${{m.Model}}</strong>${{m.Model === k.best_model ? " ★" : ""}}</td>
        <td>${{(m.Accuracy*100).toFixed(2)}}%</td>
        <td>${{(m.Precision*100).toFixed(2)}}%</td>
        <td>${{(m.Recall*100).toFixed(2)}}%</td>
        <td><strong>${{m["F1-Score"].toFixed(3)}}</strong></td>
        <td><strong>${{m["ROC-AUC"].toFixed(3)}}</strong></td>
        <td>${{m["PR-AUC"].toFixed(3)}}</td>
      </tr>`).join("")}}
  </tbody>`;

// Alerts Table
document.getElementById("alerts-table").innerHTML = `
  <thead><tr><th>Amount</th><th>Type</th><th>Merchant</th><th>Country</th><th>Intl</th><th>New Dev</th><th>Failed PIN</th><th>Fraud Prob</th><th>Actual</th></tr></thead>
  <tbody>
    ${{DATA.alerts.map(a => `
      <tr>
        <td><strong>${{fmtUSD(a.amount)}}</strong></td>
        <td>${{a.transaction_type}}</td>
        <td>${{a.merchant_category}}</td>
        <td>${{a.country}}</td>
        <td>${{a.is_international ? "Yes" : "No"}}</td>
        <td>${{a.is_new_device ? "Yes" : "No"}}</td>
        <td>${{a.failed_pin_attempts}}</td>
        <td><span class="pill pill-high">${{(a.fraud_probability*100).toFixed(1)}}%</span></td>
        <td><span class="pill ${{a.actual_fraud ? "pill-high" : "pill-ok"}}">${{a.actual_fraud ? "FRAUD" : "LEGIT"}}</span></td>
      </tr>`).join("")}}
  </tbody>`;
</script>
</body>
</html>"""

    out_file = DASHBOARD_DIR / "dashboard_static.html"
    out_file.write_text(html_content, encoding="utf-8")
    print(f"Saved standalone interactive dashboard to {out_file}")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        from generate_dataset import generate_dataset
        df_raw = generate_dataset(RAW_PATH)
    else:
        df_raw = pd.read_csv(RAW_PATH)

    df_clean, cleaning_report = run_data_cleaning(df_raw)
    eda_summary = run_eda(df_clean)
    generate_charts(df_clean)
    results_df, best_model_name, model_extras = train_and_evaluate_models(df_clean)
    build_static_html_dashboard(df_clean, cleaning_report, eda_summary, results_df, best_model_name, model_extras)
    print("\nPIPELINE COMPLETE SUCCESSFULLY.")


if __name__ == "__main__":
    main()
