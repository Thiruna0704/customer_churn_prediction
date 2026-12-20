"""
Customer Churn Prediction - full pipeline (Phases 2 to 6).

Run:  python run_project.py
Does: load -> clean -> EDA charts -> train 5 models with cross-validation ->
      tune best model -> evaluate on held-out test set -> permutation importance ->
      predictions CSV -> save model.
All numbers are calculated from the data; nothing is hard-coded.
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from churn_utils import (CATEGORICAL_FEATURES, CLEAN_PATH, DATA_URL, FEATURE_COLUMNS,
                         MODEL_PATH, NUMERIC_FEATURES, OUTPUT_DIR, RAW_PATH, TARGET,
                         risk_category, predict_customer)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
sns.set_theme(style="whitegrid")


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ------------------------------------------------------------------ PHASE 2
def load_data():
    section("PHASE 2: LOAD DATA")
    if RAW_PATH.exists():
        print(f"Using local file: {RAW_PATH}")
        df = pd.read_csv(RAW_PATH)
    else:
        try:
            print("Downloading dataset from IBM GitHub ...")
            df = pd.read_csv(DATA_URL)
            RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(RAW_PATH, index=False)
        except Exception as e:
            raise SystemExit(
                f"Could not download the dataset ({e}).\n"
                f"Download it manually from:\n{DATA_URL}\nand save it as:\n{RAW_PATH}"
            )
    print("First 5 rows:\n", df.head())
    print("\nShape (rows, columns):", df.shape)
    print("\nColumn names:", list(df.columns))
    print("\nData types:\n", df.dtypes)
    return df


def clean_data(df):
    section("PHASE 2: DATA CLEANING")
    print("Missing values (NaN) per column:\n", df.isna().sum()[df.isna().sum() > 0])
    print("Duplicate rows:", df.duplicated().sum(), "| Duplicate customerIDs:", df["customerID"].duplicated().sum())
    df = df.drop_duplicates().copy()

    # Blank strings (" ") hide inside text columns; turn them into real NaN.
    df = df.replace(r"^\s*$", np.nan, regex=True)
    # TotalCharges is text because of blanks -> convert to number.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = int(df["TotalCharges"].isna().sum())
    print(f"\nTotalCharges missing after conversion: {n_missing}")
    print("Their tenure values:", df.loc[df["TotalCharges"].isna(), "tenure"].unique(),
          "(tenure 0 = brand-new customers who have not been billed yet)")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # SeniorCitizen is 0/1 in the file; use Yes/No like the other categorical columns.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # Target: Yes -> 1, No -> 0
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    print("\nOutliers (IQR rule):")
    for col in NUMERIC_FEATURES:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        print(f"  {col}: {n} outliers (kept: they are real customers)")
    print("\nNumerical features :", NUMERIC_FEATURES)
    print("Categorical features:", CATEGORICAL_FEATURES)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nCleaned dataset saved -> {CLEAN_PATH}  shape={df.shape}")
    return df


# ------------------------------------------------------------------ PHASE 3
def run_eda(df):
    section("PHASE 3: EXPLORATORY DATA ANALYSIS")
    OUTPUT_DIR.mkdir(exist_ok=True)
    eda = OUTPUT_DIR / "eda"
    eda.mkdir(exist_ok=True)
    d = df.copy()
    d["ChurnLabel"] = d[TARGET].map({1: "Churn", 0: "No Churn"})
    palette = {"No Churn": "#4c9f70", "Churn": "#d9534f"}
    insights = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(eda / name, dpi=120)
        plt.close(fig)

    # 1-2 churn distribution and percentage
    counts = d["ChurnLabel"].value_counts()
    rate = d[TARGET].mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.countplot(data=d, x="ChurnLabel", order=["No Churn", "Churn"], palette=palette, ax=ax[0])
    ax[0].set_title("Customer Churn Distribution")
    ax[1].pie(counts[["No Churn", "Churn"]], labels=["No Churn", "Churn"], autopct="%1.1f%%",
              colors=[palette["No Churn"], palette["Churn"]], startangle=90)
    ax[1].set_title("Churn Percentage")
    save(fig, "01_churn_distribution.png")
    insights.append(f"Overall churn rate is {rate:.1f}% ({counts.get('Churn', 0)} of {len(d)} customers). "
                    "The data is imbalanced, so accuracy alone is misleading.")

    # 3-6 churn rate per category
    def rate_plot(col, fname, title):
        r = d.groupby(col)[TARGET].mean().mul(100).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=r.index, y=r.values, color="#d9534f", ax=ax)
        for i, v in enumerate(r.values):
            ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
        ax.set_ylabel("Churn rate (%)")
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=15)
        save(fig, fname)
        insights.append(f"{col}: highest churn in '{r.index[0]}' ({r.iloc[0]:.1f}%), "
                        f"lowest in '{r.index[-1]}' ({r.iloc[-1]:.1f}%).")

    rate_plot("gender", "03_gender_churn.png", "Churn Rate by Gender")
    rate_plot("Contract", "04_contract_churn.png", "Churn Rate by Contract")
    rate_plot("InternetService", "05_internet_churn.png", "Churn Rate by Internet Service")
    rate_plot("PaymentMethod", "06_payment_churn.png", "Churn Rate by Payment Method")

    # 7-9 distributions
    for i, col in enumerate(NUMERIC_FEATURES, start=7):
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=d, x=col, hue="ChurnLabel", palette=palette, kde=True, bins=30, ax=ax)
        ax.set_title(f"{col} Distribution")
        save(fig, f"{i:02d}_{col.lower()}_distribution.png")

    # 10-11 churn vs tenure / monthly charges
    d["TenureGroup"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
    d["ChargesGroup"] = pd.qcut(d["MonthlyCharges"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    for col, grp, num, fname in [("tenure", "TenureGroup", "tenure", "10_churn_by_tenure.png"),
                                 ("MonthlyCharges", "ChargesGroup", "MonthlyCharges", "11_churn_by_monthly_charges.png")]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        sns.boxplot(data=d, x="ChurnLabel", y=num, order=["No Churn", "Churn"], palette=palette, ax=ax[0])
        ax[0].set_title(f"{num} by Churn")
        r = d.groupby(grp, observed=True)[TARGET].mean().mul(100)
        sns.barplot(x=r.index.astype(str), y=r.values, color="#d9534f", ax=ax[1])
        ax[1].set_ylabel("Churn rate (%)")
        ax[1].set_title(f"Churn rate by {num} group")
        save(fig, fname)
    med = d.groupby("ChurnLabel")["tenure"].median()
    mean_m = d.groupby("ChurnLabel")["MonthlyCharges"].mean()
    insights.append(f"Median tenure: {med['Churn']:.0f} months for churned vs {med['No Churn']:.0f} for retained customers.")
    insights.append(f"Average monthly charges: {mean_m['Churn']:.2f} for churned vs {mean_m['No Churn']:.2f} for retained customers.")

    # 12 correlation heatmap
    num_df = d[NUMERIC_FEATURES + [TARGET]].copy()
    num_df["SeniorCitizen"] = (d["SeniorCitizen"] == "Yes").astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    save(fig, "12_correlation_heatmap.png")
    corr = num_df.corr()[TARGET].drop(TARGET).sort_values()
    insights.append(f"Correlation with churn: strongest negative is {corr.index[0]} ({corr.iloc[0]:.2f}), "
                    f"strongest positive is {corr.index[-1]} ({corr.iloc[-1]:.2f}).")

    # 13 service usage
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.ravel(), services):
        r = d.groupby(col)[TARGET].mean().mul(100)
        sns.barplot(x=r.index, y=r.values, color="#d9534f", ax=ax)
        ax.set_title(col)
        ax.set_ylabel("Churn %")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("Churn Rate by Customer Service Usage")
    save(fig, "13_service_usage_churn.png")
    for col in ["OnlineSecurity", "TechSupport"]:
        r = d.groupby(col)[TARGET].mean().mul(100)
        insights.append(f"{col}: churn {r.get('Yes', float('nan')):.1f}% with the service vs {r.get('No', float('nan')):.1f}% without.")

    text = "\n".join(f"- {line}" for line in insights)
    (OUTPUT_DIR / "eda_insights.txt").write_text(text, encoding="utf-8")
    print("Charts saved in:", eda)
    print("\nBUSINESS INSIGHTS (calculated from the data):\n" + text)


# ------------------------------------------------------------------ PHASE 4-5
def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def get_models():
    return {
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        "Decision Tree": build_pipeline(DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": build_pipeline(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
        "KNN": build_pipeline(KNeighborsClassifier(n_neighbors=11)),
        "SVM": build_pipeline(SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [3, 5, 7, 10], "model__min_samples_leaf": [1, 5, 20]},
    "Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 8, 12],
                      "model__min_samples_leaf": [1, 3, 5]},
    "KNN": {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
    "SVM": {"model__C": [0.5, 1, 5], "model__gamma": ["scale", "auto"]},
}


def train_and_select(X_train, y_train):
    section("PHASE 4-5: TRAIN 5 MODELS WITH 5-FOLD CROSS-VALIDATION (training data only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc"}
    rows = []
    for name, pipe in get_models().items():
        print(f"Cross-validating {name} ...")
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({"Model": name, **{k.capitalize() if k != "roc_auc" else "ROC_AUC": res[f"test_{k}"].mean()
                                       for k in scoring}})
    table = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    print("\nModel comparison (mean of 5 CV folds):\n", table.round(4).to_string(index=False))
    table.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    table.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison (5-fold cross-validation)")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=120)
    plt.close(fig)

    best_name = table.loc[0, "Model"]
    print(f"\nBest model by CV ROC-AUC: {best_name}")
    print(f"Tuning {best_name} with GridSearchCV ...")
    grid = GridSearchCV(get_models()[best_name], PARAM_GRIDS[best_name], cv=cv,
                        scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("Best parameters:", grid.best_params_, "| best CV ROC-AUC:", round(grid.best_score_, 4))
    return best_name, grid.best_estimator_, grid.best_params_, grid.best_score_, table


def final_evaluation(model, X_test, y_test):
    section("PHASE 5: FINAL EVALUATION ON THE UNSEEN TEST SET")
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print({k: round(v, 4) for k, v in metrics.items()})
    print("\nClassification report:\n", classification_report(y_test, pred, target_names=["No Churn", "Churn"]))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["No Churn", "Churn"], cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix (test set)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name="Best model")
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.legend()
    ax.set_title("ROC Curve (test set)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=120)
    plt.close(fig)
    return metrics, proba


# ------------------------------------------------------------------ PHASE 6
def importance_and_predictions(model, X_test, y_test, proba, df):
    section("PHASE 6: PERMUTATION IMPORTANCE AND PREDICTIONS")
    result = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                    n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"Feature": X_test.columns, "Importance": result.importances_mean,
                        "Std": result.importances_std}).sort_values("Importance", ascending=False)
    imp.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)
    print("Top 10 features (drop in ROC-AUC when the feature is shuffled):\n", imp.head(10).round(4).to_string(index=False))
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Feature"], top["Importance"], xerr=top["Std"], color="#3b7dd8")
    ax.set_xlabel("Decrease in ROC-AUC when shuffled")
    ax.set_title("Permutation Feature Importance (test set)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    out = pd.DataFrame({
        "customerID": df.loc[X_test.index, "customerID"].values,
        "Actual_Churn": y_test.map({1: "Yes", 0: "No"}).values,
        "Predicted_Churn": np.where(proba >= 0.5, "Yes", "No"),
        "Churn_Probability": proba.round(4),
        "Risk_Level": [risk_category(p) for p in proba],
    })
    out.to_csv(OUTPUT_DIR / "customer_churn_predictions.csv", index=False)
    print("\nRisk level counts on test set:\n", out["Risk_Level"].value_counts().to_string())
    print("Actual churn rate per risk level (%):\n",
          out.assign(a=(out["Actual_Churn"] == "Yes")).groupby("Risk_Level")["a"].mean().mul(100).round(1).to_string())

    sample = {"gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
              "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
              "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
              "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
              "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
              "MonthlyCharges": 95.5, "TotalCharges": 191.0}
    p, label, risk = predict_customer(model, sample)
    print(f"\nNew customer example -> {label}, probability {p:.1%}, {risk}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    df = clean_data(load_data())
    run_eda(df)

    X, y = df[FEATURE_COLUMNS], df[TARGET]  # customerID is NOT a feature
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}, "
          f"churn rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

    best_name, model, params, cv_auc, table = train_and_select(X_train, y_train)
    metrics, proba = final_evaluation(model, X_test, y_test)
    importance_and_predictions(model, X_test, y_test, proba, df)

    joblib.dump(model, MODEL_PATH)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(
        {"best_model": best_name, "best_params": {k: str(v) for k, v in params.items()},
         "cv_roc_auc": cv_auc, "test_metrics": metrics}, indent=2), encoding="utf-8")
    section("DONE")
    print(f"Model saved -> {MODEL_PATH}")
    print(f"Charts, CSVs and metrics.json -> {OUTPUT_DIR}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":  # required on Windows when using n_jobs=-1
    main()
