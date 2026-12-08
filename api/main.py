import joblib, numpy as np, pandas as pd
from scipy.optimize import minimize
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="WealthQuant AI — Personal Finance & Quantitative Advisor API", version="1.0.0")
art = joblib.load("models/wealthquant_pipeline.joblib")
assets = art["assets"]
cov_df = pd.DataFrame(art["ann_cov"]).loc[assets, assets]
hist_ret = np.array([art["ann_hist_ret"][a] for a in assets])
alpha_21d = np.array([art["latest_alpha_21d"][a] for a in assets])
# Blend historical drift with ML 21-day annualized alpha signal
expected_ret = 0.65 * hist_ret + 0.35 * (alpha_21d * 12.0)

class AdvisorRequest(BaseModel):
    monthly_income: float = Field(..., gt=0, example=120000.0)
    monthly_expenses: float = Field(..., ge=0, example=55000.0)
    current_savings: float = Field(default=150000.0, ge=0)
    monthly_sip: float = Field(..., gt=0, example=35000.0)
    horizon_years: int = Field(..., ge=1, le=40, example=10)
    goal_amount: float = Field(..., gt=0, example=8500000.0)
    risk_profile: str = Field(default="Balanced", example="Balanced")

def optimize_portfolio(risk_profile: str):
    n = len(assets)
    cov = cov_df.values
    rf = 0.065
    max_cap = 0.40 if risk_profile == "Conservative" else (0.55 if risk_profile == "Balanced" else 0.70)
    vol_cap = 0.09 if risk_profile == "Conservative" else (0.14 if risk_profile == "Balanced" else 0.22)

    def neg_sharpe(w):
        ret = float(np.dot(w, expected_ret))
        vol = float(np.sqrt(np.dot(w.T, np.dot(cov, w)))) + 1e-8
        return -(ret - rf) / vol

    cons = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: vol_cap - float(np.sqrt(np.dot(w.T, np.dot(cov, w))))},
    ]
    bounds = [(0.05, max_cap) for _ in range(n)]
    res = minimize(neg_sharpe, np.ones(n) / n, method="SLSQP", bounds=bounds, constraints=cons)
    weights = res.x if res.success else np.ones(n) / n
    weights = weights / np.sum(weights)

    p_ret = float(np.dot(weights, expected_ret))
    p_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov, weights))))
    sharpe = (p_ret - rf) / (p_vol + 1e-8)
    return weights, p_ret, p_vol, sharpe

def run_monte_carlo(initial: float, sip: float, years: int, mu: float, sigma: float, n_sims: int = 500):
    rng = np.random.default_rng(42)
    months = years * 12
    dt = 1.0 / 12.0
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), size=(n_sims, months))
    balances = np.full(n_sims, float(initial))
    yearly_p10, yearly_p50, yearly_p90 = [initial], [initial], [initial]

    for m in range(1, months + 1):
        balances = (balances + sip) * np.exp(shocks[:, m - 1])
        if m % 12 == 0:
            yearly_p10.append(round(float(np.percentile(balances, 10)), 2))
            yearly_p50.append(round(float(np.percentile(balances, 50)), 2))
            yearly_p90.append(round(float(np.percentile(balances, 90)), 2))
    return balances, yearly_p10, yearly_p50, yearly_p90

@app.get("/health")
def health():
    return {"status": "healthy", "assets_tracked": assets}

@app.post("/advise")
def generate_advice(req: AdvisorRequest):
    try:
        surplus = req.monthly_income - req.monthly_expenses
        savings_rate = round((surplus / req.monthly_income) * 100, 1)
        emergency_target = req.monthly_expenses * 6
        emergency_gap = max(0.0, emergency_target - req.current_savings)

        weights, p_ret, p_vol, sharpe = optimize_portfolio(req.risk_profile)
        final_bals, p10, p50, p90 = run_monte_carlo(req.current_savings, req.monthly_sip, req.horizon_years, p_ret, p_vol)
        goal_prob = round(float(np.mean(final_bals >= req.goal_amount) * 100), 1)
        total_invested = req.current_savings + req.monthly_sip * 12 * req.horizon_years

        allocation = [
            {
                "asset": assets[i],
                "weight_pct": round(float(weights[i] * 100), 2),
                "monthly_sip_amt": round(float(weights[i] * req.monthly_sip), 2),
                "expected_return_pct": round(float(expected_ret[i] * 100), 2),
                "ml_alpha_21d_pct": round(float(alpha_21d[i] * 100), 2),
            }
            for i in range(len(assets))
        ]

        return {
            "financial_health": {
                "monthly_surplus": round(surplus, 2),
                "savings_rate_pct": savings_rate,
                "emergency_fund_target": round(emergency_target, 2),
                "emergency_fund_gap": round(emergency_gap, 2),
                "sip_feasible": req.monthly_sip <= max(surplus, 0),
            },
            "portfolio_metrics": {
                "expected_annual_return_pct": round(p_ret * 100, 2),
                "annual_volatility_pct": round(p_vol * 100, 2),
                "sharpe_ratio": round(sharpe, 2),
            },
            "allocation": allocation,
            "projection": {
                "years": list(range(0, req.horizon_years + 1)),
                "p10_conservative": p10,
                "p50_median": p50,
                "p90_optimistic": p90,
                "total_invested": round(total_invested, 2),
                "median_final_corpus": p50[-1],
                "goal_success_probability_pct": goal_prob,
            },
            "qlib_factors": art["latest_factors"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
