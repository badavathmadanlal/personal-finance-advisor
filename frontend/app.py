import pandas as pd, plotly.express as px, plotly.graph_objects as go, requests, streamlit as st

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="WealthQuant AI", page_icon="📈", layout="wide")
st.title("📈 WealthQuant AI — Quantitative Personal Finance & Portfolio Advisor")
st.markdown("Powered by **Qlib-Style Alpha Factor Engineering**, **Gradient Boosting Return Forecasting**, **MPT Sharpe Optimization**, and **Monte Carlo SIP Simulation**.")

with st.sidebar:
    st.header("💼 Financial Profile & Goal")
    income = st.number_input("Monthly Income (₹)", min_value=10000, value=120000, step=5000)
    expenses = st.number_input("Monthly Expenses (₹)", min_value=0, value=55000, step=2500)
    savings = st.number_input("Current Invested Corpus (₹)", min_value=0, value=150000, step=25000)
    sip = st.number_input("Planned Monthly SIP (₹)", min_value=1000, value=35000, step=2500)
    years = st.slider("Investment Horizon (Years)", 1, 30, 10)
    goal = st.number_input("Target Wealth Goal (₹)", min_value=50000, value=8500000, step=100000)
    risk = st.selectbox("Risk Appetite", ["Conservative", "Balanced", "Aggressive"], index=1)
    run_btn = st.button("Generate Quantitative Plan", type="primary", use_container_width=True)

payload = {
    "monthly_income": float(income), "monthly_expenses": float(expenses),
    "current_savings": float(savings), "monthly_sip": float(sip),
    "horizon_years": int(years), "goal_amount": float(goal), "risk_profile": risk
}

res = requests.post(f"{API_URL}/advise", json=payload, timeout=10).json()
fh, pm, proj = res["financial_health"], res["portfolio_metrics"], res["projection"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Median Projected Corpus", f"₹{proj['median_final_corpus']:,.0f}", f"Invested: ₹{proj['total_invested']:,.0f}")
m2.metric("Goal Success Probability", f"{proj['goal_success_probability_pct']}%", f"Target: ₹{goal:,.0f}")
m3.metric("Portfolio Expected Return", f"{pm['expected_annual_return_pct']}% / yr", f"Vol: {pm['annual_volatility_pct']}%")
m4.metric("Portfolio Sharpe Ratio", f"{pm['sharpe_ratio']}", f"Savings Rate: {fh['savings_rate_pct']}%")

if not fh["sip_feasible"]:
    st.warning(f"⚠️ Planned SIP (₹{sip:,.0f}) exceeds your monthly surplus (₹{fh['monthly_surplus']:,.0f}).")
if fh["emergency_fund_gap"] > 0:
    st.info(f"🛡️ Recommendation: Build an additional ₹{fh['emergency_fund_gap']:,.0f} liquid emergency buffer (6x monthly expenses).")

tab1, tab2 = st.tabs(["🎯 Optimal Allocation & Monte Carlo Wealth", "🧬 Qlib Alpha Factors & Signals"])

with tab1:
    c1, c2 = st.columns([1, 1.3])
    alloc_df = pd.DataFrame(res["allocation"])
    with c1:
        st.subheader("MPT Sharpe-Optimal Asset Mix")
        fig_pie = px.pie(alloc_df, values="weight_pct", names="asset", hole=0.45)
        st.plotly_chart(fig_pie, use_container_width=True)
        st.dataframe(alloc_df[["asset", "weight_pct", "monthly_sip_amt", "expected_return_pct"]], use_container_width=True)

    with c2:
        st.subheader("Monte Carlo Wealth Projection (500 Simulations)")
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(x=proj["years"], y=proj["p90_optimistic"], name="90th Percentile (Bull)", line=dict(dash="dot", color="#2ecc71")))
        fig_mc.add_trace(go.Scatter(x=proj["years"], y=proj["p50_median"], name="50th Percentile (Median)", line=dict(width=3, color="#3498db")))
        fig_mc.add_trace(go.Scatter(x=proj["years"], y=proj["p10_conservative"], name="10th Percentile (Bear)", line=dict(dash="dot", color="#e74c3c")))
        fig_mc.add_hline(y=goal, line_dash="dash", annotation_text="Target Goal", line_color="#f1c40f")
        fig_mc.update_layout(xaxis_title="Years", yaxis_title="Portfolio Value (₹)", height=420)
        st.plotly_chart(fig_mc, use_container_width=True)

with tab2:
    st.subheader("Live Qlib-Style Cross-Sectional Factor Matrix")
    fac_df = pd.DataFrame(res["qlib_factors"]).T.reset_index().rename(columns={"index": "Asset"})
    st.dataframe(fac_df.round(4), use_container_width=True)
    fig_alpha = px.bar(alloc_df, x="asset", y="ml_alpha_21d_pct", color="ml_alpha_21d_pct", title="ML 21-Day Forward Alpha Forecast (%)", color_continuous_scale=["#e74c3c", "#2ecc71"])
    st.plotly_chart(fig_alpha, use_container_width=True)
