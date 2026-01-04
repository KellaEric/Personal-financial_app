# =========================
# AI FINANCIAL INTELLIGENCE APP
# Single-file Streamlit Application
# =========================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from prophet import Prophet
import matplotlib.pyplot as plt

# =========================
# STREAMLIT CONFIG
# =========================
st.set_page_config(
    page_title="AI Financial Intelligence",
    layout="wide"
)

st.title("💰 AI Financial Intelligence System")
st.caption("Income • Expenses • Tax • ML • Faith-based Stewardship")

# =========================
# GHANA TAX CONFIG
# =========================
PAYE_BRACKETS = [
    (365, 0.00),
    (110, 0.05),
    (130, 0.10),
    (3000, 0.175),
    (16395, 0.25),
    (float("inf"), 0.30)
]

TITHE_RATE = 0.10
INVESTMENT_TAX_RATE = 0.10

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("📥 Enter Financial Data")

income_sources = {
    "Punch Group Ltd (ML/AI Engineer)": 4000,
    "Teaching & Mentoring": 2500,
    "Marshall University Lecturing": 1800
}

st.sidebar.subheader("Income (GHS)")
income_data = []
for k, v in income_sources.items():
    amount = st.sidebar.number_input(k, value=float(v))
    income_data.append([k, "income", amount])

st.sidebar.subheader("Expenses (GHS)")
expense_categories = {
    "Rent": "Needs",
    "Food": "Needs",
    "Electricity": "Needs",
    "Family Support": "Needs",
    "Transport": "Needs",
    "Clothes": "Wants",
    "Soap": "Wants",
    "Pomade": "Wants",
    "Miscellaneous": "Wants",
    "Church/Giving": "Giving",
    "Investment": "Giving",
    "Education": "Giving"
}

expense_data = []
for cat, typ in expense_categories.items():
    val = st.sidebar.number_input(cat, value=0.0)
    expense_data.append([cat, typ, "expense", val])

# =========================
# DATAFRAME
# =========================
df_income = pd.DataFrame(income_data, columns=["category","group","amount"])
df_expense = pd.DataFrame(expense_data, columns=["category","group","type","amount"])

df = pd.concat([
    df_income.assign(type="income"),
    df_expense
])

# =========================
# SUMMARY METRICS
# =========================
total_income = df[df.type=="income"].amount.sum()
total_expense = df[df.type=="expense"].amount.sum()
savings = total_income - total_expense

col1, col2, col3 = st.columns(3)
col1.metric("Total Income (GHS)", f"{total_income:,.2f}")
col2.metric("Total Expenses (GHS)", f"{total_expense:,.2f}")
col3.metric("Net Savings (GHS)", f"{savings:,.2f}")

# =========================
# DASHBOARD CHARTS
# =========================
st.subheader("📊 Spending Priority Dashboard")

priority = df[df.type=="expense"].groupby("group")["amount"].sum()

fig, ax = plt.subplots()
ax.pie(priority, labels=priority.index.tolist(), autopct="%1.1f%%")
ax.set_title("Needs vs Wants vs Giving")
st.pyplot(fig)

# =========================
# GHANA PAYE TAX ENGINE
# =========================
def compute_paye(monthly_income):
    remaining = monthly_income
    tax = 0
    for limit, rate in PAYE_BRACKETS:
        taxable = min(remaining, limit)
        tax += taxable * rate
        remaining -= taxable
        if remaining <= 0:
            break
    return tax

paye_tax = compute_paye(total_income)
tithe = TITHE_RATE * total_income
investment_tax = INVESTMENT_TAX_RATE * df[df.category=="Investment"].amount.sum()

st.subheader("🧾 Ghana Tax & Giving Breakdown")
st.write({
    "PAYE Tax (Est.)": round(paye_tax,2),
    "Tithe (10%)": round(tithe,2),
    "Investment Tax": round(investment_tax,2),
    "Total Deductions": round(paye_tax+tithe+investment_tax,2)
})

# =========================
# ML – ANOMALY DETECTION
# =========================
st.subheader("🔍 ML Overspending Detection")

if total_expense > 0:
    model = IsolationForest(contamination=0.15, random_state=42)
    df_expense["anomaly"] = model.fit_predict(df_expense[["amount"]])

    anomalies = df_expense[df_expense.anomaly == -1]
    if not anomalies.empty:
        st.warning("⚠️ Potential Overspending Detected")
        st.dataframe(anomalies[["category","amount"]])
    else:
        st.success("No abnormal spending detected")

# =========================
# PROPHET FORECAST (SIMULATED MONTHLY)
# =========================
st.subheader("📈 Expense Forecast (Prophet)")

months = pd.date_range("2024-01-01", periods=12, freq="M")
ts = pd.DataFrame({
    "ds": months,
    "y": np.random.normal(total_expense, total_expense*0.1, 12)
})

model = Prophet()
model.fit(ts)
future = model.make_future_dataframe(periods=6, freq="M")
forecast = model.predict(future)

st.line_chart(forecast.set_index("ds")["yhat"])

# =========================
# FAITH-BASED STEWARDSHIP SCORE
# =========================
st.subheader("✝️ Faith-Based Stewardship Score")

giving_ratio = df[df.group=="Giving"].amount.sum() / total_income if total_income else 0
savings_ratio = savings / total_income if total_income else 0

score = 0
score += min(giving_ratio*40, 40)
score += min(savings_ratio*40, 40)
score += 20

st.metric("Stewardship Score", f"{int(score)}/100")
st.write({
    "Giving Ratio": round(giving_ratio,2),
    "Savings Ratio": round(savings_ratio,2)
})

# =========================
# AI FINANCE ASSISTANT
# =========================
st.subheader("🤖 Personal AI Finance Assistant")

question = st.text_input("Ask about your finances")

if question:
    if giving_ratio < 0.10:
        st.info("📖 Biblical Insight: Consider increasing giving to align with stewardship principles.")
    if savings_ratio < 0.20:
        st.warning("⚠️ Financial Risk: Savings below recommended 20%.")
    if priority.get("Wants",0) > priority.get("Needs",0):
        st.error("Overspending on wants detected.")
    else:
        st.success("Your finances are reasonably balanced.")

st.caption("Built for AI Engineers • Ghana Context • Faith & Wisdom")
