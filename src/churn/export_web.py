"""Export the trained logistic-regression pipeline to JSON for the static demo page.

Usage:  python -m churn.export_web          (writes docs/model.json)
"""
import argparse
import json
from pathlib import Path

from churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, churn_threshold, model_path
from churn.predict import load_model

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "docs" / "model.json"


def export(out: Path = DEFAULT_OUT) -> Path:
    pipe = load_model()
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        raise SystemExit(
            f"The saved model is {type(model).__name__}, which has no coefficients. "
            "The web demo needs a linear model (logistic regression)."
        )
    prep = pipe.named_steps["prep"]
    scaler = prep.named_transformers_["num"]
    onehot = prep.named_transformers_["cat"]
    coefs = model.coef_[0]

    # ColumnTransformer output order: all numeric columns first, then each categorical
    # feature's one-hot columns, in the order defined in config.py.
    n = len(NUMERIC_FEATURES)
    numeric = [
        {"name": name, "mean": float(mean), "scale": float(scale), "coef": float(w)}
        for name, mean, scale, w in zip(
            NUMERIC_FEATURES, scaler.mean_, scaler.scale_, coefs[:n]
        )
    ]
    categorical, i = [], n
    for name, cats in zip(CATEGORICAL_FEATURES, onehot.categories_):
        categorical.append(
            {
                "name": name,
                "categories": [str(c) for c in cats],
                "coefs": [float(w) for w in coefs[i : i + len(cats)]],
            }
        )
        i += len(cats)

    metrics_file = model_path().parent / "metrics.json"
    report = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    payload = {
        "intercept": float(model.intercept_[0]),
        "threshold": churn_threshold(),
        "numeric": numeric,
        "categorical": categorical,
        "model_name": report.get("best_model", "logreg"),
        "metrics": report.get("test_metrics", {}),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    print("Wrote", export(Path(parser.parse_args().out)))
