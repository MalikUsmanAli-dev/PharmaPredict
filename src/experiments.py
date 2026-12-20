"""Evidence experiments for CCA2 (design conflicts). Run: python src/experiments.py"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from features import build_table
ROOT = Path(__file__).resolve().parents[1]
daily = pd.read_csv(ROOT/"powerbi"/"daily_sales.csv", parse_dates=["date"]).pivot(index="date", columns="drug", values="units")
weekly = pd.read_csv(ROOT/"data"/"weekly_clean.csv", parse_dates=["week_start"], index_col="week_start")
rows = []
# (A) granularity: how noisy is the series we forecast?  naive WAPE at day vs week level (2019 only)
for c in weekly.columns:
    d = daily[c]; w = weekly[c]
    dn = d.shift(1)[d.index >= "2019-01-01"]; dy = d[d.index >= "2019-01-01"]
    wn = w.shift(1)[w.index >= "2019-01-01"]; wy = w[w.index >= "2019-01-01"]
    rows.append(dict(drug=c, cv_daily=d.std()/d.mean(), cv_weekly=w.std()/w.mean(),
                     naive_WAPE_daily=(dy-dn).abs().sum()/dy.sum()*100, naive_WAPE_weekly=(wy-wn).abs().sum()/wy.sum()*100))
A = pd.DataFrame(rows).round(2); A.to_csv(ROOT/"outputs"/"exp_granularity.csv", index=False)
# (B) leakage: random shuffle split vs chronological split, same RF, same features
rows = []
for c in weekly.columns:
    X, y = build_table(weekly[c])
    cut = X.index < "2019-01-01"
    rf = RandomForestRegressor(200, max_depth=6, random_state=42, n_jobs=-1).fit(X[cut], y[cut])
    t_mae = mean_absolute_error(y[~cut], rf.predict(X[~cut]))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=len(X[~cut])/len(X), shuffle=True, random_state=42)
    r_mae = mean_absolute_error(yte, RandomForestRegressor(200, max_depth=6, random_state=42, n_jobs=-1).fit(Xtr, ytr).predict(Xte))
    rows.append(dict(drug=c, MAE_random_split=r_mae, MAE_time_split=t_mae))
B = pd.DataFrame(rows); B["optimism_pct"] = ((B.MAE_time_split-B.MAE_random_split)/B.MAE_time_split*100)
B = B.round(2); B.to_csv(ROOT/"outputs"/"exp_leakage.csv", index=False)
print(A.to_string(index=False)); print(B.to_string(index=False))
print("mean optimism %", B.optimism_pct.mean().round(1))
