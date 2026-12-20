# Customer Churn Prediction Using Machine Learning

Predicts whether a telecom customer is likely to leave, using the IBM Telco Customer Churn dataset
(7,043 customers, 21 columns, target `Churn`). Includes data cleaning, EDA, 5 models with
cross-validation, tuning, permutation importance, and a Streamlit app.

## Quick start (Windows 11, VS Code terminal)
```powershell
# 1. Install Python 3.10+ from python.org (tick "Add Python to PATH"), and VS Code + Python + Jupyter extensions
python --version

# 2. Open this folder in VS Code (File > Open Folder), then Terminal > New Terminal
python -m venv venv
venv\Scripts\activate          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

# 3. Run the whole pipeline (about 1-3 minutes)
python run_project.py

# 4. Test everything (10 tests)
python test_project.py

# 5. Launch the web app (opens http://localhost:8501)
streamlit run app.py
```

## Project structure
| File / folder | Purpose |
|---|---|
| `run_project.py` | Phases 2-6: cleaning, EDA, training, evaluation, importance, predictions, saves the model |
| `churn_utils.py` | Shared paths, feature lists, validation, risk thresholds, prediction helper |
| `app.py` | Streamlit dashboard |
| `test_project.py` | Phase 8 tests |
| `data/raw`, `data/processed` | Original and cleaned dataset |
| `models/customer_churn_best_model.pkl` | Saved scikit-learn Pipeline (preprocessing + model) |
| `outputs/` | `metrics.json`, `model_comparison.csv/png`, `confusion_matrix.png`, `roc_curve.png`, `feature_importance.png`, `customer_churn_predictions.csv`, `eda/*.png`, `eda_insights.txt` |

## Workflow
1. Load data (auto-download, or place the CSV in `data/raw/Telco-Customer-Churn.csv`).
2. Clean: blank `TotalCharges` -> numeric (11 new customers with tenure 0 filled with 0), encode `Churn` Yes/No -> 1/0, drop `customerID` from features.
3. EDA: 13 chart groups + auto-generated insights.
4. Stratified 80/20 split; `ColumnTransformer` (StandardScaler + OneHotEncoder) inside a `Pipeline`.
5. 5-fold cross-validation on the training set for Logistic Regression, Decision Tree, Random Forest, KNN, SVM. Best model by ROC-AUC is tuned with GridSearchCV.
6. Final evaluation on the untouched test set; permutation importance; predictions CSV with risk levels.

## Results
Open `outputs/metrics.json` and `outputs/model_comparison.csv` for the exact numbers from your run and copy them here.

| Metric (test set) | Value |
|---|---|
| Accuracy / Precision / Recall / F1 / ROC-AUC | _paste from metrics.json_ |

Which metric matters? Only about 1 in 4 customers churns, so accuracy can mislead. **Recall** (catching real churners) and **ROC-AUC** (ranking quality) matter most; the models use `class_weight="balanced"` to improve recall at the cost of precision.

## Risk levels
High >= 60%, Medium >= 30%, Low < 30% churn probability (`churn_utils.py`). These are configurable business rules, not guaranteed outcomes.

## Google Colab (optional)
Upload `churn_utils.py` and `run_project.py` (Files panel), then in a cell run `!pip install -q scikit-learn seaborn` and `!python run_project.py`.
Download the model: `from google.colab import files; files.download("models/customer_churn_best_model.pkl")`.

## Troubleshooting
- `FileNotFoundError ... model`: run `python run_project.py` first.
- `ModuleNotFoundError`: activate the venv, then `pip install -r requirements.txt`.
- Model won't load / `InconsistentVersionWarning`: re-run `run_project.py` with the same scikit-learn you use in the app.
- Dataset download fails: download the CSV manually from the IBM GitHub link and save it in `data/raw/`.

## Limitations
One dataset from one company; no time dimension; the model shows correlation, not causes; probabilities are not calibrated guarantees.

## Future enhancements
XGBoost/LightGBM, SHAP explanations, threshold tuning by retention cost, batch CSV upload in the app, deployment on Streamlit Community Cloud.

## GitHub
```powershell
git init
git add .
git commit -m "Customer churn prediction project"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-churn-prediction.git
git push -u origin main
```
Create the empty repository on github.com first. Never commit passwords or API keys (`.gitignore` already excludes `.env`).
