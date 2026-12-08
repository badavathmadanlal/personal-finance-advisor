import os, joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

FACTOR_COLS = ["ROC_5", "ROC_20", "STD_20", "MA_RATIO_10", "MA_RATIO_50", "RSI_14", "VOL_Z_20", "DD_60"]

def compute_qlib_factors(df):
    out = []
    for asset, g in df.groupby("asset", sort=False):
        g = g.sort_values("date").copy()
        c = g["close"]
        v = g["volume"]
        g["ROC_5"] = c.pct_change(5)
        g["ROC_20"] = c.pct_change(20)
        g["STD_20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
        g["MA_RATIO_10"] = c / c.rolling(10).mean() - 1.0
        g["MA_RATIO_50"] = c / c.rolling(50).mean() - 1.0
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean() + 1e-8
        g["RSI_14"] = 100.0 - (100.0 / (1.0 + gain / loss))
        g["VOL_Z_20"] = (v - v.rolling(20).mean()) / (v.rolling(20).std() + 1e-8)
        g["DD_60"] = c / c.rolling(60).max() - 1.0
        g["FWD_RET_21D"] = c.shift(-21) / c - 1.0
        out.append(g)
    return pd.concat(out, ignore_index=True)

def train_model():
    print("Loading multi-asset market panel from data/market_panel.csv...")
    raw = pd.read_csv("data/market_panel.csv")
    panel = compute_qlib_factors(raw).dropna(subset=FACTOR_COLS + ["FWD_RET_21D"]).reset_index(drop=True)

    # Time-series split (80% train, 20% out-of-sample test)
    dates = sorted(panel["date"].unique())
    split_date = dates[int(len(dates) * 0.8)]
    train_df = panel[panel["date"] < split_date]
    test_df = panel[panel["date"] >= split_date]

    print("Training Qlib-Style Alpha Return Forecaster (HistGradientBoosting)...")
    model = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.04, l2_regularization=1.0, random_state=42)
    model.fit(train_df[FACTOR_COLS], train_df["FWD_RET_21D"])

    preds = model.predict(test_df[FACTOR_COLS])
    ic, _ = spearmanr(test_df["FWD_RET_21D"], preds)
    rmse = np.sqrt(mean_squared_error(test_df["FWD_RET_21D"], preds))
    print(f"Out-of-Sample Rank IC: {ic:.4f} | Test RMSE: {rmse:.4f}")

    # Latest factor snapshot & annualized covariance for MPT optimizer
    latest_panel = compute_qlib_factors(raw).dropna(subset=FACTOR_COLS)
    latest_snapshot = latest_panel.sort_values("date").groupby("asset").tail(1).set_index("asset")
    latest_preds = pd.Series(model.predict(latest_snapshot[FACTOR_COLS]), index=latest_snapshot.index)

    piv = raw.pivot(index="date", columns="asset", values="close").pct_change().dropna()
    ann_cov = (piv.cov() * 252).to_dict()
    ann_hist_ret = (piv.mean() * 252).to_dict()
    ann_vol = (piv.std() * np.sqrt(252)).to_dict()

    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "model": model,
        "factor_cols": FACTOR_COLS,
        "assets": list(latest_snapshot.index),
        "latest_factors": latest_snapshot[FACTOR_COLS].to_dict(orient="index"),
        "latest_alpha_21d": latest_preds.to_dict(),
        "ann_cov": ann_cov,
        "ann_hist_ret": ann_hist_ret,
        "ann_vol": ann_vol,
    }, "models/wealthquant_pipeline.joblib")
    print("Model & quantitative covariance artifact saved to models/wealthquant_pipeline.joblib")

if __name__ == "__main__":
    train_model()
