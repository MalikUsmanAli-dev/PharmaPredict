"""PharmaPredict end-to-end pipeline.

Run from the repository root:  python src/pipeline.py
Steps: load -> clean -> weekly aggregation -> EDA -> time-based split ->
tune (validation) -> refit -> test evaluation -> export for Power BI / app.
"""
import json
import itertools
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import FEATURES, build_table, make_row

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "salesdaily_raw.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PBI = ROOT / "powerbi"
MODELS = ROOT / "models"
for p in (OUT, FIG, PBI, MODELS, ROOT / "data"):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
VAL_START, TEST_START = "2018-01-01", "2019-01-01"
ATC = {
    "M01AB": "Anti-inflammatory (acetic acid derivatives)",
    "M01AE": "Anti-inflammatory (propionic acid derivatives)",
    "N02BA": "Analgesic (salicylic acid derivatives)",
    "N02BE": "Analgesic/antipyretic (paracetamol-type)",
    "N05B": "Anxiolytics",
    "N05C": "Hypnotics and sedatives",
    "R03": "Obstructive airway disease drugs",
    "R06": "Antihistamines (systemic)",
}
CODES = list(ATC)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


# ----------------------------------------------------------------- 1. clean
def load_and_clean():
    raw = pd.read_csv(RAW)
    log = {"raw_rows": len(raw), "raw_cols": raw.shape[1]}
    raw["date"] = pd.to_datetime(raw["datum"], format="%m/%d/%Y", errors="coerce")
    log["bad_dates"] = int(raw["date"].isna().sum())
    log["duplicate_rows"] = int(raw.duplicated().sum())
    log["duplicate_dates"] = int(raw["date"].duplicated().sum())
    log["missing_values"] = int(raw[CODES].isna().sum().sum())
    log["negative_values"] = int((raw[CODES] < 0).sum().sum())
    df = (raw.dropna(subset=["date"]).drop_duplicates("date")
             .sort_values("date").set_index("date")[CODES])
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    log["missing_days_in_range"] = int(len(full) - len(df))
    df = df.reindex(full).interpolate(limit=3)          # none expected here
    df[CODES] = df[CODES].clip(lower=0)
    log["first_day"], log["last_day"] = str(df.index.min().date()), str(df.index.max().date())
    # 'Hour' column of the source is dropped: it is a transaction-time summary
    # that is not known before the week being forecast.
    log["dropped_columns"] = ["Year", "Month", "Hour", "Weekday Name", "datum (parsed to date)"]
    return df, log


def to_weekly(df):
    wk = df.resample("W-MON", label="left", closed="left").sum()
    cnt = df.resample("W-MON", label="left", closed="left").count()["M01AB"]
    wk = wk[cnt == 7]                                   # keep complete Mon-Sun weeks only
    wk.index.name = "week_start"
    return wk


# ------------------------------------------------------------------- 2. EDA
def eda(df, wk):
    stats = {}
    tot = wk.sum().sort_values(ascending=False)
    stats["share_pct"] = (tot / tot.sum() * 100).round(1).to_dict()
    stats["mean_week"] = wk.mean().round(1).to_dict()
    stats["cv"] = (wk.std() / wk.mean()).round(2).to_dict()
    stats["zero_day_pct"] = ((df == 0).mean() * 100).round(1).to_dict()
    # IQR outliers on daily data
    q1, q3 = df.quantile(.25), df.quantile(.75)
    iqr = q3 - q1
    stats["outlier_days_pct"] = (((df > q3 + 1.5 * iqr) | (df < q1 - 1.5 * iqr)).mean() * 100).round(1).to_dict()
    dow = df.groupby(df.index.dayofweek).mean()
    stats["dow_index"] = (dow / dow.mean()).round(2).T.to_dict()
    mon = wk.groupby(wk.index.month).mean()
    stats["month_index"] = (mon / mon.mean()).round(2).T.to_dict()
    yr = wk.groupby(wk.index.year).sum()
    stats["annual_total"] = yr.round(0).T.to_dict()
    stats["corr"] = wk.corr().round(2).to_dict()

    # F1 share + trend
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    tot.sort_values().plot.barh(ax=ax[0], color="#2a6f97")
    ax[0].set_title("Total units sold by drug class (2014-2019)"); ax[0].set_xlabel("units")
    wk["N02BE"].plot(ax=ax[1], color="#2a6f97", lw=.8, label="weekly")
    wk["N02BE"].rolling(8).mean().plot(ax=ax[1], color="#d62828", lw=1.6, label="8-week mean")
    ax[1].set_title("N02BE weekly units"); ax[1].legend(frameon=False); ax[1].set_xlabel("")
    fig.tight_layout(); fig.savefig(FIG / "eda_share_trend.png"); plt.close(fig)

    # F2 seasonality heatmap (month index) + weekday
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    mi = (mon / mon.mean()).T
    im = ax[0].imshow(mi.values, cmap="RdYlBu_r", vmin=.6, vmax=1.5, aspect="auto")
    ax[0].set_xticks(range(12)); ax[0].set_xticklabels(range(1, 13))
    ax[0].set_yticks(range(8)); ax[0].set_yticklabels(mi.index)
    ax[0].set_title("Monthly seasonality index (1.0 = average)"); ax[0].set_xlabel("month")
    fig.colorbar(im, ax=ax[0], fraction=.04)
    (dow / dow.mean()).plot(ax=ax[1], marker="o"); ax[1].legend(frameon=False, fontsize=6, ncol=2)
    ax[1].set_xticks(range(7)); ax[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax[1].set_title("Weekday demand index"); ax[1].axhline(1, color="grey", lw=.5)
    fig.tight_layout(); fig.savefig(FIG / "eda_seasonality.png"); plt.close(fig)

    # F3 distributions + correlation
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    df.boxplot(ax=ax[0], grid=False, showfliers=True, flierprops={"markersize": 2})
    ax[0].set_yscale("log"); ax[0].set_title("Daily units by class (log scale, outliers shown)")
    c = wk.corr()
    im = ax[1].imshow(c.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax[1].set_xticks(range(8)); ax[1].set_xticklabels(c.columns, rotation=45)
    ax[1].set_yticks(range(8)); ax[1].set_yticklabels(c.columns)
    for i in range(8):
        for j in range(8):
            ax[1].text(j, i, f"{c.values[i, j]:.1f}", ha="center", va="center", fontsize=6)
    ax[1].set_title("Correlation of weekly sales"); fig.colorbar(im, ax=ax[1], fraction=.04)
    fig.tight_layout(); fig.savefig(FIG / "eda_dist_corr.png"); plt.close(fig)
    return stats


# --------------------------------------------------------------- 3. models
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mae = mean_absolute_error(y, p)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    nz = y > 0
    mape = float(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100) if nz.any() else np.nan
    wape = float(np.abs(y - p).sum() / max(y.sum(), 1e-9) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "WAPE": wape}


def model_factory(name, **hp):
    if name == "Linear Regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Random Forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **hp)
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=2, verbosity=0, **hp)
    raise ValueError(name)


GRIDS = {
    "Linear Regression": [{}],
    "Random Forest": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l)
                      for n, d, l in itertools.product([200, 400], [4, 8, None], [1, 3])],
    "XGBoost": [dict(n_estimators=n, max_depth=d, learning_rate=lr, subsample=.8)
                for n, d, lr in itertools.product([150, 300], [2, 3, 4], [.03, .1])],
}


def baseline_preds(series, idx):
    """naive = last week, ma4 = mean of previous 4 weeks (both leak-free)."""
    s = series
    naive = s.shift(1).reindex(idx)
    ma4 = s.shift(1).rolling(4).mean().reindex(idx)
    return {"Naive (last week)": naive.values, "Moving average (4 wk)": ma4.values}


def run():
    df, clean_log = load_and_clean()
    wk = to_weekly(df)
    stats = eda(df, wk)
    clean_log["weekly_rows"] = len(wk)
    clean_log["weekly_first"], clean_log["weekly_last"] = str(wk.index.min().date()), str(wk.index.max().date())

    rows, preds_all, best_hp, imp_rows, resid_sd = [], [], {}, [], {}
    fitted = {}
    val_rmse = {}   # validation RMSE of each tuned model -> used for model selection
    for code in CODES:
        s = wk[code]
        X, y = build_table(s)
        tr = X.index < VAL_START
        va = (X.index >= VAL_START) & (X.index < TEST_START)
        te = X.index >= TEST_START
        trva = X.index < TEST_START

        # ---- tune on validation (training data only) -------------------
        best_hp[code] = {}
        for name, grid in GRIDS.items():
            scores = []
            for hp in grid:
                m = model_factory(name, **hp).fit(X[tr], y[tr])
                scores.append((metrics(y[va], m.predict(X[va]))["RMSE"], hp))
            sc, hp_ = min(scores, key=lambda t: t[0])
            best_hp[code][name] = hp_
            val_rmse[(code, name)] = sc

        # ---- final fit on train+validation, evaluate once on test ------
        test_pred = {}
        for name in GRIDS:
            m = model_factory(name, **best_hp[code][name]).fit(X[trva], y[trva])
            test_pred[name] = m.predict(X[te])
            fitted[(code, name)] = m
            if name != "Linear Regression":
                imp_rows += [{"drug": code, "model": name, "feature": f, "importance": float(v)}
                             for f, v in zip(FEATURES, m.feature_importances_)]
        test_pred.update(baseline_preds(s, X.index[te]))
        for name, p in test_pred.items():
            rows.append({"drug": code, "model": name, **metrics(y[te], p)})
            for d_, a_, p_ in zip(X.index[te], y[te], p):
                preds_all.append({"week_start": d_, "drug": code, "model": name,
                                  "actual": float(a_), "predicted": float(p_)})

    met = pd.DataFrame(rows)
    pred = pd.DataFrame(preds_all)
    pred["error"] = pred["predicted"] - pred["actual"]
    pred["abs_error"] = pred["error"].abs()

    # overall (pooled over drug classes) metrics per model
    pooled = []
    for name, g in pred.groupby("model"):
        pooled.append({"model": name, **metrics(g["actual"], g["predicted"])})
    pooled = pd.DataFrame(pooled).sort_values("MAE")
    # macro-average of per-drug MAE-based skill vs naive
    wide = met.pivot(index="drug", columns="model", values="MAE")
    skill = (1 - wide.div(wide["Naive (last week)"], axis=0)).round(3)

    # Best model per drug (lowest test RMSE among the permitted ML models)
    # model selection uses VALIDATION RMSE only (the test set is never used to choose)
    ml = met[met.model.isin(GRIDS)].copy()
    ml["val_RMSE"] = [val_rmse[(d, m)] for d, m in zip(ml.drug, ml.model)]
    best_by_drug = ml.loc[ml.groupby("drug")["val_RMSE"].idxmin()][["drug", "model", "val_RMSE", "MAE", "RMSE", "MAPE", "WAPE"]]
    ml.to_csv(PBI / "model_selection_validation.csv", index=False)
    sel = best_by_drug.set_index("drug")["model"]
    pred_sel = pred[pred.apply(lambda r: sel[r.drug] == r.model, axis=1)]
    selected_pooled = metrics(pred_sel.actual, pred_sel.predicted)
    nv = pred[pred.model == "Naive (last week)"]
    selected_pooled["naive_MAE"] = metrics(nv.actual, nv.predicted)["MAE"]

    # ---- final production models: refit on ALL data (train+val+test) ----
    final = {}
    summary_models = {}
    for _, r in best_by_drug.iterrows():
        code, name = r["drug"], r["model"]
        X, y = build_table(wk[code])
        m = model_factory(name, **best_hp[code][name]).fit(X, y)
        te_res = pred[(pred.drug == code) & (pred.model == name)]["error"].values
        final[code] = {"model": m, "model_name": name, "residual_sd": float(np.std(te_res, ddof=1))}
        summary_models[code] = name
    joblib.dump({"models": final, "features": FEATURES, "atc": ATC,
                 "last_week": str(wk.index.max().date())}, MODELS / "pharmapredict_models.joblib", compress=3)

    # ---- future forecast (8 weeks, recursive) --------------------------
    fut = []
    for code in CODES:
        hist = list(wk[code].values)
        d = wk.index.max()
        for h in range(1, 9):
            d = d + pd.Timedelta(weeks=1)
            x = pd.DataFrame([make_row(hist, d)])[FEATURES]
            yhat = max(float(final[code]["model"].predict(x)[0]), 0.0)
            sd = final[code]["residual_sd"] * np.sqrt(h)  # widen interval with horizon
            fut.append({"week_start": d, "drug": code, "horizon_weeks": h,
                        "forecast": yhat, "lower_95": max(yhat - 1.96 * sd, 0), "upper_95": yhat + 1.96 * sd,
                        "model": final[code]["model_name"]})
            hist.append(yhat)
    fut = pd.DataFrame(fut)

    # ---------------------------------------------------- Power BI exports
    weekly_long = wk.reset_index().melt("week_start", var_name="drug", value_name="units")
    weekly_long["year"] = weekly_long["week_start"].dt.year
    weekly_long["month"] = weekly_long["week_start"].dt.month
    weekly_long["month_name"] = weekly_long["week_start"].dt.strftime("%b")
    weekly_long["description"] = weekly_long["drug"].map(ATC)
    weekly_long.to_csv(PBI / "weekly_sales.csv", index=False)
    d_long = df.reset_index().rename(columns={"index": "date"}).melt("date", var_name="drug", value_name="units")
    d_long["weekday"] = d_long["date"].dt.day_name()
    d_long["weekday_no"] = d_long["date"].dt.dayofweek + 1
    d_long.to_csv(PBI / "daily_sales.csv", index=False)
    pred["description"] = pred["drug"].map(ATC)
    pred.to_csv(PBI / "test_predictions.csv", index=False)
    met.to_csv(PBI / "model_metrics.csv", index=False)
    pooled.to_csv(PBI / "model_metrics_pooled.csv", index=False)
    fut["description"] = fut["drug"].map(ATC)
    fut.to_csv(PBI / "future_forecast.csv", index=False)
    pd.DataFrame([{"drug": k, "description": v} for k, v in ATC.items()]).to_csv(PBI / "drug_dim.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(PBI / "feature_importance.csv", index=False)
    wk.to_csv(ROOT / "data" / "weekly_clean.csv")

    # ---------------------------------------------------- result figures
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4), sharex=True)
    for ax, code in zip(axs.ravel(), CODES):
        g = pred[(pred.drug == code) & (pred.model == summary_models[code])]
        ax.plot(g.week_start, g.actual, color="#264653", lw=1, label="actual")
        ax.plot(g.week_start, g.predicted, color="#e76f51", lw=1, label="predicted")
        ax.set_title(f"{code} ({summary_models[code]})", fontsize=8)
        ax.tick_params(axis="x", rotation=45, labelsize=6)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Test period (2019): actual vs predicted weekly units, best model per class")
    fig.tight_layout(); fig.savefig(FIG / "res_actual_vs_pred.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    piv = met.pivot(index="drug", columns="model", values="MAE")
    piv = piv[["Naive (last week)", "Moving average (4 wk)", "Linear Regression", "Random Forest", "XGBoost"]]
    (piv.div(wk.mean(), axis=0) * 100).plot.bar(ax=ax, width=.8)
    ax.set_ylabel("MAE as % of mean weekly units"); ax.set_title("Test MAE relative to demand level")
    ax.legend(frameon=False, fontsize=7, ncol=2); plt.xticks(rotation=0)
    fig.tight_layout(); fig.savefig(FIG / "res_model_compare.png"); plt.close(fig)

    ex = pred[(pred.drug == "N02BE") & (pred.model == summary_models["N02BE"])]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].scatter(ex.actual, ex.predicted, s=12, color="#2a6f97")
    lim = [0, max(ex.actual.max(), ex.predicted.max()) * 1.05]
    ax[0].plot(lim, lim, "k--", lw=.7); ax[0].set_xlabel("actual"); ax[0].set_ylabel("predicted")
    ax[0].set_title(f"N02BE actual vs predicted ({summary_models['N02BE']})")
    ax[1].hist(ex.error, bins=15, color="#e76f51"); ax[1].axvline(0, color="k", lw=.7)
    ax[1].set_title("N02BE prediction error (predicted - actual)")
    fig.tight_layout(); fig.savefig(FIG / "res_error_analysis.png"); plt.close(fig)

    imp = pd.DataFrame(imp_rows)
    imp = imp.groupby("feature")["importance"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.4)); imp.plot.barh(ax=ax, color="#2a9d8f")
    ax.set_title("Mean feature importance (RF and XGBoost, all classes)")
    fig.tight_layout(); fig.savefig(FIG / "res_feature_importance.png"); plt.close(fig)

    # ---------------------------------------------------------- summaries
    summary = {
        "clean_log": clean_log, "eda": stats,
        "split": {"train": "2014-01 to 2017-12 (tuning fit)", "validation": "2018", "test": "2019-01 to last full week (Oct 2019)",
                  "n_train_weeks": int((wk.index < VAL_START).sum()),
                  "n_val_weeks": int(((wk.index >= VAL_START) & (wk.index < TEST_START)).sum()),
                  "n_test_weeks": int((wk.index >= TEST_START).sum())},
        "best_hyperparameters": best_hp,
        "pooled_metrics": pooled.round(3).to_dict("records"),
        "per_drug_metrics": met.round(3).to_dict("records"),
        "selected_pooled": selected_pooled,
        "best_model_per_drug": best_by_drug.round(3).to_dict("records"),
        "skill_vs_naive_MAE": skill.to_dict(),
    }
    (OUT / "results_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(pooled.round(3).to_string(index=False))
    print(best_by_drug.round(2).to_string(index=False)); print(selected_pooled)
    print(skill.to_string())


if __name__ == "__main__":
    run()
