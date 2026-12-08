<div align="center">

# 📈 WealthQuant AI — Quantitative Personal Finance & Portfolio Advisor

*An end-to-end quantitative wealth advisory engine combining Qlib-style cross-sectional alpha factors, Gradient Boosting return forecasting, Modern Portfolio Theory (MPT) Sharpe optimization, and Monte Carlo SIP simulations.*

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Quant_Engine-Qlib--Style_Alpha-0A66C2?style=for-the-badge" alt="Qlib Style" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render" />
</p>

<p align="center">
  <a href="https://personal-finance-advisor-u2ba.onrender.com/"><b>🌐 Live App</b></a> •
  <a href="https://github.com/badavathmadanlal/personal-finance-advisor"><b>💻 GitHub Repo</b></a> •
  <a href="https://www.linkedin.com/in/badavathmadanlal/"><b>👨‍💻 Author</b></a>
</p>

</div>

---

## 🚀 Overview

**WealthQuant AI** is an institutional-grade personal finance planning and quantitative asset-allocation platform inspired by **Microsoft Qlib**. Instead of relying on static rules of thumb, the system extracts **8 rolling cross-sectional alpha factors** across multi-asset Indian market series (`NIFTY50_INDEX`, `NIFTY_NEXT50`, `GOLD_ETF`, `GSEC_10Y_BOND`, `LIQUID_TBILL_ETF`), forecasts 21-day forward returns via **Histogram-Based Gradient Boosting**, solves a constrained **Maximum-Sharpe Mean-Variance Optimization** problem using `SciPy SLSQP`, and projects long-term goal attainment across **500 Geometric Brownian Motion (GBM) Monte Carlo paths**.

> ⚠️ **Note:** This project uses simulated multi-asset market time-series calibrated to Indian equity, gold, sovereign bond, and T-bill return/correlation structures for academic and portfolio demonstration—not licensed financial advice.

---

## 🎯 Project Objectives

| 📌 Objective | Description |
|:---|:---|
| **Qlib-Style Factor Engineering** | Compute rolling momentum (`ROC_5`, `ROC_20`), annualized volatility (`STD_20`), moving-average ratios, `RSI_14`, volume z-scores, and 60-day drawdowns. |
| **ML Forward-Return Forecasting** | Train a regularized `HistGradientBoostingRegressor` on time-ordered splits to predict 21-day forward asset alpha without look-ahead bias. |
| **Risk-Constrained MPT Optimization** | Solve for maximum Sharpe ratio weights subject to profile-specific volatility ceilings and single-asset concentration caps. |
| **Stochastic Goal Probability** | Run 500-path monthly SIP Monte Carlo simulations to quantify 10th, 50th, and 90th percentile wealth trajectories and target goal hit rates. |
| **Personal Cash-Flow Diagnostics** | Evaluate savings rate, monthly investable surplus feasibility, and 6-month liquid emergency fund adequacy. |
| **Interactive Advisory Dashboard** | Deliver real-time portfolio allocation charts, Monte Carlo fan curves, and live factor matrices via FastAPI and Streamlit. |

---

## ✨ Key Features

| Module | Description |
|:---|:---|
| 🎯 **MPT Sharpe-Optimal Allocator** | Dynamically computes asset weights and exact monthly SIP rupee splits across `Conservative`, `Balanced`, and `Aggressive` profiles. |
| 🎲 **Monte Carlo SIP Simulator** | Simulates 500 correlated market trajectories over 1–30 year horizons to compute median corpus and goal success probability. |
| 🧬 **Qlib Cross-Sectional Factor Matrix** | Displays real-time technical/alpha factor snapshots and 21-day ML return forecasts across all 5 tracked asset classes. |
| 💼 **Personal Financial Health Audit** | Flags SIP cash-flow over-commitments and calculates exact emergency fund shortfalls (`6x` monthly expenses). |
| 📊 **Interactive Plotly Visualizations** | Donut allocation breakdown, multi-percentile wealth projection curves with goal threshold markers, and alpha signal bar charts. |

---

## 🧬 Quantitative Alpha Factor Library

| Factor | Formula / Window | Financial Intuition |
|:---|:---|:---|
| **`ROC_5` / `ROC_20`** | $P_t / P_{t-k} - 1$ | Short-term and medium-term price momentum signals |
| **`STD_20`** | $\sigma_{20}(r_t) \times \sqrt{252}$ | Realized annualized rolling volatility regime |
| **`MA_RATIO_10` / `50`** | $P_t / \text{SMA}_k(P_t) - 1$ | Trend deviation and mean-reversion distance |
| **`RSI_14`** | $100 - \frac{100}{1 + \text{RS}_{14}}$ | Overbought / oversold momentum oscillator |
| **`VOL_Z_20`** | $(V_t - \mu_{V,20}) / \sigma_{V,20}$ | Abnormal liquidity and institutional volume surge detector |
| **`DD_60`** | $P_t / \max_{60}(P) - 1$ | Trailing 60-day peak-to-trough drawdown pressure |

---

## 🧭 Workflows

### ⚡ Quantitative Advisory & Portfolio Optimization Workflow
```text
 User Financial Profile (Income, Expenses, Corpus, SIP, Horizon, Goal, Risk)
                                      ↓
        Cash-Flow Surplus & 6-Month Emergency Buffer Audit
                                      ↓
   Blend Historical Asset Drift (65%) + ML 21-Day Alpha Signal (35%)
                                      ↓
      SciPy SLSQP Max-Sharpe Optimization (Volatility & Cap Constraints)
                                      ↓
       500-Path GBM Monte Carlo SIP Wealth Simulation (P10 / P50 / P90)
                                      ↓
      JSON Advisory Plan → Streamlit Dashboard & Interactive Plotly Charts
```

### 🧪 Time-Series Factor & Covariance Pipeline Workflow
```text
 Multi-Asset Market Panel (data/market_panel.csv — 7,710 asset-days)
                                ↓
      Compute 8 Rolling Qlib-Style Factors per Asset Class
                                ↓
         Chronological 80/20 Out-of-Sample Time Split
                                ↓
     Train HistGradientBoostingRegressor (21-Day Forward Return)
                                ↓
   Extract Latest Factor Snapshot & Annualized Covariance Matrix
                                ↓
     Serialize Artifact (models/wealthquant_pipeline.joblib)
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|:---|:---|
| **Quantitative & ML Modeling** | Python, Scikit-Learn (`HistGradientBoostingRegressor`), SciPy (`SLSQP` Optimizer, Spearman Rank IC), NumPy, Pandas |
| **Financial Engineering** | Modern Portfolio Theory (MPT), Mean-Variance Sharpe Optimization, Geometric Brownian Motion (GBM) Monte Carlo |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend & Visualization** | Streamlit, Plotly |
| **Deployment & DevOps** | Render, Git, GitHub, Bash |

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────────────┐
│               Streamlit Frontend                 │
│  Financial Profile Inputs • Allocation • Fan Plot│
└────────────────────────┬─────────────────────────┘
                         │ (REST / JSON)
                         ▼
┌──────────────────────────────────────────────────┐
│                 FastAPI Server                   │
│    /health   •   /advise   •   /docs (OpenAPI)   │
└────────────────────────┬─────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
┌───────────────────────┐       ┌──────────────────┐
│  SLSQP MPT Optimizer  │       │ Monte Carlo SIP  │
│ (Max Sharpe + Bounds) │       │ (500 GBM Paths)  │
└───────────────────────┘       └──────────────────┘
        ▲
        │
┌──────────────────────────────────────────────────┐
│         models/wealthquant_pipeline.joblib       │
│  Alpha Forecaster • Covariance Matrix • Factors  │
└──────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```text
personal-finance-advisor/
│
├── api/
│   ├── __init__.py
│   └── main.py                      # FastAPI MPT optimizer & Monte Carlo engine
│
├── frontend/
│   └── app.py                       # Streamlit advisory UI & Plotly charts
│
├── src/
│   ├── __init__.py
│   └── train.py                     # Qlib-style factor pipeline & ML forecaster
│
├── models/
│   └── wealthquant_pipeline.joblib  # Serialized alpha model & covariance artifact
│
├── data/
│   └── market_panel.csv             # Local market panel dataset (gitignored)
│
├── start.sh                         # Dual-process startup script for Render
├── requirements.txt                 # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📋 Project Information

| Property | Details |
|:---|:---|
| **Project Name** | WealthQuant AI — Quantitative Personal Finance & Portfolio Advisor |
| **Type** | End-to-End Quantitative FinTech & AI Engineering Project |
| **Domain** | Quantitative Finance / WealthTech / Portfolio Optimization |
| **Quant Core** | Qlib-Style Alpha Factors + Gradient Boosting + MPT + Monte Carlo |
| **Backend** | FastAPI + Uvicorn + SciPy |
| **Frontend** | Streamlit + Plotly |
| **Deployment** | Render Cloud (`personal-finance-advisor-u2ba.onrender.com`) |

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/badavathmadanlal/personal-finance-advisor.git](https://github.com/badavathmadanlal/personal-finance-advisor.git)
cd personal-finance-advisor
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

### 3. Train the Quantitative Pipeline *(Optional — Pre-trained artifact included)*
```bash
python src/train.py
```

### 4. Launch the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Launch the Streamlit Dashboard
Open a second terminal window in the project root:
```bash
source venv/Scripts/activate
streamlit run frontend/app.py
```

---

## 🔌 API Overview

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/health` | Verifies API uptime and lists tracked asset classes |
| `POST` | `/advise` | Accepts income, expenses, savings, SIP, horizon, goal, and risk profile; returns optimal asset weights, Monte Carlo percentiles, and Qlib factor metrics |
| `GET` | `/docs` | Interactive Swagger UI for testing advisory payloads directly in the browser |

---

## ⚠️ Limitations

- **Simulated Asset Series:** Uses synthetic correlated multi-asset daily series rather than a paid real-time NSE/BSE market data feed.
- **Tax & Expense Ratio Simplification:** Projections model gross pre-tax portfolio returns without factoring in LTCG/STCG tax slabs or fund expense ratios.
- **Free-Tier Cold Starts:** Hosted on Render's free instance, which spins down after 15 minutes of inactivity (~45s initial wake-up latency).

---

## 🔮 Future Scope

- **Live NSE/Yahoo Finance Ingestion:** Connect automated daily OHLCV loaders to refresh cross-sectional alpha factors on live market closes.
- **Black-Litterman & CVaR Optimization:** Extend mean-variance optimization with Conditional Value-at-Risk (CVaR) tail-risk constraints and user market views.
- **Tax-Aware Rebalancing Engine:** Incorporate Indian LTCG/STCG holding-period rules and automated SIP step-up schedules.
- **LLM Financial Copilot:** Add a natural-language advisor layer to explain portfolio rebalancing trade-offs in plain language.

---

## 👨‍💻 Author

**Badavath Madanlal**

🎓 **B.Tech — Computer Science & Engineering**  
🏫 **National Institute of Technology, Silchar**  

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/badavathmadanlal)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/badavathmadanlal/)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
