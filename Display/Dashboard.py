import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")

OUTPUT_DIR = "outputs"

scored = pd.read_csv(f"{OUTPUT_DIR}/scored_customers.csv")
drivers = pd.read_csv(f"{OUTPUT_DIR}/churn_drivers.csv")

st.title("📊 Customer Churn Dashboard")
st.caption("Analyze customer churn risk and identify high-priority retention cases.")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", len(scored))
c2.metric("Historical Churn Rate", f"{scored['churned'].mean():.1%}")
c3.metric("High Risk Customers", int((scored["risk_tier"] == "High").sum()))
c4.metric(
    "Avg. Monthly Spend at Risk",
    f"₹{scored.loc[scored['risk_tier'] == 'High', 'monthly_spend'].sum():,.0f}"
)

st.divider()

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Feature Impact")

    fig, ax = plt.subplots(figsize=(6, 4))

    colors = [
        "#C44E52" if effect == "Increases churn risk" else "#55A868"
        for effect in drivers["effect"]
    ]

    ax.barh(drivers["feature"], drivers["coefficient"], color=colors)
    ax.set_xlabel("Coefficient")
    ax.axvline(0, color="black", linewidth=0.8)

    st.pyplot(fig)

with right_col:
    st.subheader("Risk Distribution")

    fig, ax = plt.subplots(figsize=(6, 4))

    tier_counts = scored["risk_tier"].value_counts().reindex(
        ["Low", "Medium", "High"]
    )

    ax.bar(
        tier_counts.index,
        tier_counts.values,
        color=["#55A868", "#DD8452", "#C44E52"],
    )

    st.pyplot(fig)

st.divider()

st.subheader("Customer List")

tier_filter = st.multiselect(
    "Risk Tier",
    ["Low", "Medium", "High"],
    default=["High"],
)

plan_filter = st.multiselect(
    "Plan Type",
    scored["plan_type"].unique().tolist(),
    default=scored["plan_type"].unique().tolist(),
)

filtered = scored[
    scored["risk_tier"].isin(tier_filter)
    & scored["plan_type"].isin(plan_filter)
]

st.dataframe(
    filtered[
        [
            "customer_id",
            "plan_type",
            "tenure_months",
            "monthly_spend",
            "support_tickets",
            "days_since_last_login",
            "churn_risk_score",
            "risk_tier",
        ]
    ]
    .sort_values("churn_risk_score", ascending=False)
    .style.format(
        {
            "churn_risk_score": "{:.1%}",
            "monthly_spend": "₹{:.0f}",
        }
    ),
    height=400,
)

st.download_button(
    "Download CSV",
    filtered.to_csv(index=False),
    file_name="retention_outreach_list.csv",
)