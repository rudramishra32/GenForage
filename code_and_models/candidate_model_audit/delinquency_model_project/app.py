"""Local Flask interface for the saved GELDIUM Logistic Regression model."""

from flask import Flask, render_template, request
import numpy as np
import pandas as pd

import csv
from pathlib import Path
from model import BUNDLE_PATH, DelinquencyModel

app = Flask(__name__)

# Load the saved model bundle. The classifier and its fitted preprocessing
# remain unchanged; dropdown choices are read from its fitted encoder.
model = DelinquencyModel.load(BUNDLE_PATH)
REQUIRED_FEATURES = model.feature_names

encoder = (
    model.pipeline.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["onehot"]
)
CATEGORY_OPTIONS = {
    name: [str(value) for value in values]
    for name, values in zip(model.categorical_features, encoder.categories_)
}

NUMERIC_LIMITS = {
    "Age": (0, 120),
    "Income": (0, None),
    "Credit_Score": (300, 850),
    "Credit_Utilization": (0, 1),
    "Loan_Balance": (0, None),
    "Debt_to_Income_Ratio": (0, None),
    "Account_Tenure": (0, None),
}


def top_drivers(df, n=4):
    """Rank which inputs pushed this score up or down (coefficient x scaled value)."""
    pre = model.pipeline.named_steps["preprocessor"]
    clf = model.pipeline.named_steps["classifier"]
    x = pre.transform(df)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    parts = x[0] * clf.coef_[0]
    names = pre.get_feature_names_out()
    ranked = sorted(zip(names, parts), key=lambda p: -abs(p[1]))[:n]
    top = max((abs(v) for _, v in ranked), default=1) or 1
    return [
        {"label": nm.split("__", 1)[1].replace("_", " "), "up": bool(v > 0), "width": round(abs(v) / top * 100)}
        for nm, v in ranked if abs(v) > 1e-9
    ]


def read_customer_record(form):
    """Parse the submitted fields and reject empty or unsupported inputs."""
    if not any(form.get(name, "").strip() for name in REQUIRED_FEATURES):
        raise ValueError("Enter at least one customer detail before generating an estimate.")

    record = {}
    for name in REQUIRED_FEATURES:
        raw_value = form.get(name, "").strip()
        if raw_value == "":
            record[name] = np.nan
            continue

        if name in NUMERIC_LIMITS:
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise ValueError(f"{name.replace('_', ' ')} must be a number.") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name.replace('_', ' ')} must be a finite number.")
            lower, upper = NUMERIC_LIMITS[name]
            if lower is not None and value < lower:
                raise ValueError(f"{name.replace('_', ' ')} must be at least {lower}.")
            if upper is not None and value > upper:
                raise ValueError(f"{name.replace('_', ' ')} must be no more than {upper}.")
            record[name] = value
            continue

        supported = CATEGORY_OPTIONS.get(name)
        if supported is not None and raw_value not in supported:
            choices = ", ".join(supported)
            raise ValueError(f"Choose a supported value for {name.replace('_', ' ')}: {choices}.")
        record[name] = raw_value

    return record


@app.route("/")
def intro():
    """Landing page for the project."""
    return render_template("intro.html")


@app.route("/predict", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        try:
            record = read_customer_record(request.form)
            df = pd.DataFrame([record], columns=REQUIRED_FEATURES)
            probability = float(model.predict_proba(df)[0])
            threshold = float(model.threshold)
            is_flagged = probability >= threshold
            result = {
                "probability": probability,
                "prediction": "Delinquent" if is_flagged else "Not Delinquent",
                "threshold": threshold,
                "delinquent": bool(is_flagged),
                "drivers": top_drivers(df),
            }
        except (TypeError, ValueError) as exc:
            error = str(exc)

    return render_template(
        "index.html",
        required=REQUIRED_FEATURES,
        categories=CATEGORY_OPTIONS,
        result=result,
        error=error,
    )


@app.route("/fairness")
def fairness():
    """Show the saved fairness audit table."""
    path = Path(__file__).parent / "reports" / "fairness_results.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = {}
    for r in rows:
        groups.setdefault(r["group_feature"].lstrip("_").replace("_", " "), []).append(r)
    return render_template("fairness.html", groups=groups)


if __name__ == "__main__":
    # Keep the demo local and disable Flask's interactive debugger.
    app.run(host="127.0.0.1", port=5000, debug=False)
