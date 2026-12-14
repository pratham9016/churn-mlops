"""Train: compare models with stratified CV, evaluate best on a hold-out set, save artifacts.

Usage:  python -m churn.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

from churn.config import MODEL_DIR, RANDOM_STATE, churn_threshold
from churn.data import clean, load_raw, split_xy, validate
from churn.features import build_pipeline


def candidates() -> dict:
    """Class imbalance is handled with class weights (no resampling leakage risk)."""
    return {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }


def run(data_path: str | None = None, model_dir: str | Path | None = None) -> dict:
    model_dir = Path(model_dir or MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = clean(load_raw(data_path))
    validate(df)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 1) Model selection with 5-fold stratified CV on the TRAIN set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",  # PR-AUC
    }
    rows = []
    for name, est in candidates().items():
        res = cross_validate(build_pipeline(est), X_train, y_train, cv=cv, scoring=scoring,
                             n_jobs=-1)
        rows.append({"model": name, **{m: float(res[f"test_{m}"].mean()) for m in scoring}})
        print(f"{name:24s} " + "  ".join(f"{m}={rows[-1][m]:.3f}" for m in scoring))
    results = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    best_name = results.iloc[0]["model"]
    print(f"\nBest by PR-AUC: {best_name}")

    # 2) Refit the winner on all training data, evaluate ONCE on the hold-out test set
    best = build_pipeline(candidates()[best_name]).fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= churn_threshold()).astype(int)
    test_metrics = {
        "recall": float(recall_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
    }
    print("\nHold-out test set:\n", classification_report(y_test, pred, digits=3))

    # 3) Save artifacts: model, training reference sample (for drift), metrics
    joblib.dump(best, model_dir / "model.joblib")
    X_train.sample(min(1000, len(X_train)), random_state=RANDOM_STATE).to_csv(
        model_dir / "reference_sample.csv", index=False
    )
    report = {"best_model": best_name, "cv_results": results.to_dict("records"),
              "test_metrics": test_metrics}
    (model_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to the Telco churn CSV")
    run(parser.parse_args().data)
