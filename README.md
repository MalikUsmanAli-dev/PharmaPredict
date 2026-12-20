# PharmaPredict - Medicine Demand Forecasting and Inventory Intelligence

Air University, Kamra Campus | Department of Computer Science | Data Science (BSCS-F23, VII) | Instructor: Mustajab Hussain
Group: **<Member 1 - Reg. No.>, <Member 2 - Reg. No.>, <Member 3 - Reg. No.>**  (edit before submission)

Forecasts **next-week unit demand for 8 pharmaceutical (ATC) drug classes** from 2014-2019 pharmacy point-of-sale data and turns the forecast into a reorder point / suggested order. Results are explored in a Streamlit app and a Power BI report.

## Algorithms (all from the permitted list)
Linear Regression, Random Forest, XGBoost - compared against two non-ML baselines (naive last-week, 4-week moving average). One tuned model per drug class; the model is chosen on **validation** RMSE only.
> ARIMA (in the original proposal) is *not* used: it is not on the permitted-algorithm list in the CCA brief.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/pipeline.py          # ~1 min: cleans, EDA figures, tunes, tests, exports powerbi/*.csv, saves models/
python src/experiments.py       # CCA2 evidence experiments (granularity, split strategy)
streamlit run app/app.py        # opens http://localhost:8501
```
Outputs: `outputs/results_summary.json`, `outputs/figures/*.png`, `powerbi/*.csv`, `models/pharmapredict_models.joblib`.

## Example
Input (app -> *Try your own data*): last 8 weekly totals `47, 44, 31, 36, 37, 49, 34, 38`, week `2019-10-07` -> output: predicted units with a 95% range. Invalid input (not 8 numbers, negative or non-numeric) shows an error message instead of a prediction.

## Repository layout
| Path | Content |
|---|---|
| `data/salesdaily_raw.csv` | Public pharma POS dataset (daily, 8 ATC classes), see Data source |
| `data/weekly_clean.csv` | Cleaned weekly (Mon-Sun) aggregates used for modelling |
| `src/features.py` | Leak-free lag/rolling/calendar features (shared by training and app) |
| `src/pipeline.py` | End-to-end pipeline |
| `src/experiments.py` | Design-conflict experiments for the CCA evidence matrix |
| `app/app.py` | Streamlit application |
| `powerbi/` | CSV data model for Power BI + `POWERBI_GUIDE.md` (+ your `.pbix` goes here) |
| `docs/` | Report PDF, slides PPTX, workflow diagram, UI screenshots (`docs/ui/`) |

## Data source
Kaggle "Pharma Sales Data" (Milan Zdravkovic): https://www.kaggle.com/milanzdravkovic/pharma-sales-data - sales of 8 ATC drug groups from one pharmacy, 2014-01-02 to 2019-10-08 (aggregated from ~600,000 transactions). The copy in `data/` was taken from a public GitHub mirror (CodeNinjaLab/my-first-project, `sales_data.csv`) because Kaggle was not reachable from the build environment; the contents are the 2,106-row daily file. Please cite the original Kaggle dataset.

## Links (fill in before submission)
- GitHub: https://github.com/MalikUsmanAli-dev/PharmaPredict.git
- Report: `docs/PharmaPredict_Report.docx`   Slides: `docs/PharmaPredict_Presentation.pptx`
- Power BI file: `powerbi/PharmaPredict.pbix`
- Live app (optional, bonus): https://<name>.streamlit.app

## Deploying (optional bonus)
Push the repo to GitHub -> https://share.streamlit.io -> *New app* -> main file `app/app.py`. All needed files (CSVs, model) are in the repo.

## Limitations
Single pharmacy, normalised units; erratic classes (R03, M01AE, N05C) are only weakly predictable; expiry prediction out of scope; decision support only, not medical advice.
