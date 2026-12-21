"""
Interactive Streamlit Dashboard for Banking Fraud Detection.

Run with:
    streamlit run dashboard/app.py
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Banking Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA = ROOT / "data" / "processed" / "banking_transactions_cleaned.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
MODEL_CMP_PATH = ROOT / "models" / "model_comparison.csv"
FI_PATH = ROOT / "models" / "feature_importance.csv"
CLEAN_REPORT_PATH = ROOT / "outputs" / "data_cleaning_report.json"


@st.cache_data
def load_data():
    df = pd.read_csv(CLEAN_DATA, parse_dates=["timestamp"])
    cmp_df = pd.read_csv(MODEL_CMP_PATH)
    fi_df = pd.read_csv(FI_PATH)
    with open(CLEAN_REPORT_PATH, encoding="utf-8") as f:
        clean_rep = json.load(f)
    return df, cmp_df, fi_df, clean_rep


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df, cmp_df, fi_df, clean_rep = load_data()
model = load_model()

# --- Sidebar Filters ---
st.sidebar.title("🛡️ Fraud Monitor Filters")
selected_types = st.sidebar.multiselect(
    "Transaction Type",
    sorted(df["transaction_type"].unique()),
    default=sorted(df["transaction_type"].unique()),
)
selected_cats = st.sidebar.multiselect(
    "Merchant Category",
    sorted(df["merchant_category"].unique()),
    default=sorted(df["merchant_category"].unique()),
)
selected_countries = st.sidebar.multiselect(
    "Country",
    sorted(df["country"].unique()),
    default=sorted(df["country"].unique()),
)
intl_filter = st.sidebar.selectbox("Geography", ["All", "Domestic Only", "International Only"])

fdf = df[
    df["transaction_type"].isin(selected_types)
    & df["merchant_category"].isin(selected_cats)
    & df["country"].isin(selected_countries)
]
if intl_filter == "Domestic Only":
    fdf = fdf[fdf["is_international"] == 0]
elif intl_filter == "International Only":
    fdf = fdf[fdf["is_international"] == 1]

# --- Header ---
st.title("🛡️ Banking Fraud Detection & Risk Analytics Dashboard")
st.caption("Interactive analytics, model performance evaluation, and real-time transaction fraud risk scoring.")

if len(fdf) == 0:
    st.warning("No transactions match the selected filters.")
    st.stop()

# --- KPI Row ---
c1, c2, c3, c4, c5 = st.columns(5)
fraud_n = int(fdf["is_fraud"].sum())
fraud_rate = fdf["is_fraud"].mean() * 100
fraud_vol = fdf.loc[fdf["is_fraud"] == 1, "amount"].sum()
total_vol = fdf["amount"].sum()
best_row = cmp_df.sort_values(["ROC-AUC", "F1-Score"], ascending=False).iloc[0]

c1.metric("Filtered Transactions", f"{len(fdf):,}")
c2.metric("Fraudulent Cases", f"{fraud_n:,}", delta=f"{fraud_rate:.2f}% rate", delta_color="inverse")
c3.metric("Total Volume", f"${total_vol:,.0f}")
c4.metric("Fraud Exposure ($)", f"${fraud_vol:,.0f}", delta=f"{(fraud_vol/max(total_vol,1))*100:.1f}% share", delta_color="inverse")
c5.metric(f"Best ROC-AUC ({best_row['Model'].split()[0]})", f"{best_row['ROC-AUC']:.3f}", delta=f"F1 {best_row['F1-Score']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Trends",
    "🌍 Risk Segmentation",
    "🤖 Model Performance",
    "🔍 Live Fraud Risk Predictor",
])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        hourly = fdf.groupby("hour").agg(txns=("is_fraud", "count"), fraud_rate=("is_fraud", "mean")).reset_index()
        hourly["fraud_rate"] *= 100
        fig_h = px.bar(
            hourly, x="hour", y="fraud_rate", color="fraud_rate",
            color_continuous_scale="RdYlBu_r",
            title="Fraud Rate (%) by Hour of Day",
            labels={"hour": "Hour (0-23)", "fraud_rate": "Fraud Rate (%)"},
        )
        st.plotly_chart(fig_h, use_container_width=True)
    with col_b:
        monthly = fdf.groupby("month_name").agg(fraud_rate=("is_fraud", "mean"), txns=("is_fraud", "count")).reset_index()
        monthly["fraud_rate"] *= 100
        fig_m = px.line(
            monthly, x="month_name", y="fraud_rate", markers=True,
            title="Monthly Fraud Rate Trend (2025)",
            labels={"month_name": "Month", "fraud_rate": "Fraud Rate (%)"},
        )
        st.plotly_chart(fig_m, use_container_width=True)

    fig_amt = px.box(
        fdf, x="risk_label", y="amount", color="risk_label", log_y=True,
        color_discrete_map={"Legitimate": "#2563EB", "Fraud": "#DC2626"},
        title="Transaction Amount Distribution (Log Scale)",
    )
    st.plotly_chart(fig_amt, use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        cat_df = fdf.groupby("merchant_category")["is_fraud"].mean().mul(100).reset_index().sort_values("is_fraud")
        fig_cat = px.bar(
            cat_df, x="is_fraud", y="merchant_category", orientation="h",
            title="Fraud Rate (%) by Merchant Category",
            labels={"is_fraud": "Fraud Rate (%)", "merchant_category": ""},
            color="is_fraud", color_continuous_scale="Reds",
        )
        st.plotly_chart(fig_cat, use_container_width=True)
    with col2:
        ctry_df = fdf.groupby("country")["is_fraud"].mean().mul(100).reset_index().sort_values("is_fraud")
        fig_ctry = px.bar(
            ctry_df, x="is_fraud", y="country", orientation="h",
            title="Fraud Rate (%) by Country",
            labels={"is_fraud": "Fraud Rate (%)", "country": ""},
            color="is_fraud", color_continuous_scale="OrRd",
        )
        st.plotly_chart(fig_ctry, use_container_width=True)

    st.subheader("Sample High-Value Fraudulent Transactions")
    st.dataframe(
        fdf[fdf["is_fraud"] == 1].sort_values("amount", ascending=False)[
            ["transaction_id", "timestamp", "amount", "transaction_type", "merchant_category", "country", "device_type", "failed_pin_attempts", "is_new_device"]
        ].head(25),
        use_container_width=True,
    )

with tab3:
    st.subheader("Model Comparison Summary")
    st.dataframe(cmp_df.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"], color="#14532d"), use_container_width=True)

    col_fi, col_cl = st.columns([3, 2])
    with col_fi:
        top_fi = fi_df.head(12).iloc[::-1]
        fig_fi = px.bar(
            top_fi, x="Importance", y="Feature", orientation="h",
            title="Top 12 Feature Importances",
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    with col_cl:
        st.markdown("#### Data Cleaning Audit Summary")
        st.json({
            "Raw Rows": clean_rep["raw_rows"],
            "Duplicates Removed": clean_rep["duplicates_removed"],
            "Currency Strings Fixed": clean_rep["currency_strings_cleaned"],
            "Negative Amounts Fixed": clean_rep["negative_amounts_corrected"],
            "Outliers Capped": clean_rep["extreme_outliers_capped"],
            "Missing Cells Before": clean_rep["raw_missing_total"],
            "Missing Cells After": clean_rep["clean_missing_total"],
            "Clean Rows": clean_rep["clean_rows"],
        })

with tab4:
    st.subheader("Score a Custom Banking Transaction")
    with st.form("predict_form"):
        p1, p2, p3 = st.columns(3)
        amount = p1.number_input("Transaction Amount ($)", min_value=1.0, max_value=50000.0, value=1450.0)
        avg_30d = p2.number_input("Customer 30-Day Avg Spend ($)", min_value=5.0, max_value=10000.0, value=120.0)
        balance = p3.number_input("Account Balance ($)", min_value=50.0, max_value=500000.0, value=6500.0)

        txn_type = p1.selectbox("Transaction Type", sorted(df["transaction_type"].unique()), index=2)
        merchant = p2.selectbox("Merchant Category", sorted(df["merchant_category"].unique()), index=1)
        country = p3.selectbox("Country", sorted(df["country"].unique()), index=0)

        age = p1.slider("Customer Age", 18, 85, 34)
        tenure = p2.slider("Account Tenure (Months)", 1, 240, 12)
        hour = p3.slider("Hour of Day", 0, 23, 2)

        distance = p1.number_input("Distance from Home (km)", min_value=0.0, max_value=15000.0, value=2500.0)
        txns_24h = p2.slider("Transactions in Last 24h", 1, 20, 6)
        failed_pin = p3.slider("Failed PIN Attempts", 0, 5, 2)

        is_intl = p1.checkbox("International Transaction", value=True)
        is_new_dev = p2.checkbox("New / Unrecognized Device", value=True)
        device = p3.selectbox("Device Type", sorted(df["device_type"].unique()))
        card = st.selectbox("Card Type", sorted(df["card_type"].unique()))

        submitted = st.form_submit_button("Predict Fraud Risk", type="primary")

    if submitted:
        channel_map = {
            "POS": "Card Present",
            "ATM": "Branch/ATM",
            "Online": "Web",
            "Mobile App": "Mobile",
            "UPI/Instant": "Mobile",
            "Wire Transfer": "Card Not Present",
        }
        row = pd.DataFrame([{
            "amount": amount,
            "avg_amount_30d": avg_30d,
            "amount_to_avg_ratio": amount / max(avg_30d, 1.0),
            "amount_to_balance_ratio": amount / max(balance, 1.0),
            "customer_age": age,
            "account_tenure_months": tenure,
            "account_balance": balance,
            "distance_from_home_km": distance,
            "transactions_last_24h": txns_24h,
            "failed_pin_attempts": failed_pin,
            "hour": hour,
            "is_weekend": 0,
            "is_late_night": int(hour in [0, 1, 2, 3, 4]),
            "is_international": int(is_intl),
            "is_new_device": int(is_new_dev),
            "high_risk_country": int(country in ["Nigeria", "Russia", "Brazil"]),
            "high_risk_merchant": int(merchant in ["Crypto/Exchange", "Luxury Goods", "Electronics", "Gaming"]),
            "transaction_type": txn_type,
            "merchant_category": merchant,
            "channel": channel_map[txn_type],
            "card_type": card,
            "country": country,
            "device_type": device,
        }])
        prob = float(model.predict_proba(row)[0, 1])
        risk_tier = "HIGH RISK — Flag for Review" if prob >= 0.5 else ("MEDIUM RISK — Step-Up Auth" if prob >= 0.25 else "LOW RISK — Approve")
        if prob >= 0.5:
            st.error(f"🚨 **{risk_tier}** | Predicted Fraud Probability: **{prob*100:.1f}%**")
        elif prob >= 0.25:
            st.warning(f"⚠️ **{risk_tier}** | Predicted Fraud Probability: **{prob*100:.1f}%**")
        else:
            st.success(f"✅ **{risk_tier}** | Predicted Fraud Probability: **{prob*100:.1f}%**")
        st.progress(min(1.0, prob))
