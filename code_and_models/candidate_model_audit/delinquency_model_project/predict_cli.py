"""Prediction CLI / batch prediction with input validation.

Probabilities are finite and in [0, 1]. Invalid inputs are rejected with a
clear error message. Handles missing values (imputation), unseen categories
(OneHotEncoder handle_unknown='ignore'), and missing required fields.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import numpy as np
import pandas as pd

from config import CATEGORICAL_FEATURES, ID_COL, NUMERIC_FEATURES, TARGET
from model import BUNDLE_PATH, DelinquencyModel

REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
NUMERIC_SET = set(NUMERIC_FEATURES)


def load_model(path=BUNDLE_PATH) -> DelinquencyModel:
    return DelinquencyModel.load(path)


def _validate_single(record: dict) -> pd.DataFrame:
    """Validate one record and return a one-row DataFrame. Raises ValueError on invalid input."""
    if not isinstance(record, dict):
        raise ValueError("Input must be a JSON object/dict with feature names as keys.")

    missing = [f for f in REQUIRED_FEATURES if f not in record or record[f] is None]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}. Required: {REQUIRED_FEATURES}")

    row = {}
    for f in REQUIRED_FEATURES:
        val = record[f]
        if f in NUMERIC_SET:
            if val is None:
                raise ValueError(f"Missing required field(s): {f}. Required: {REQUIRED_FEATURES}")
            try:
                fval = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Field '{f}' must be numeric; got {val!r}.")
            # NaN represents a missing value and will be imputed by the pipeline.
            if np.isnan(fval):
                row[f] = np.nan
            elif not np.isfinite(fval):
                raise ValueError(f"Field '{f}' must be a finite number; got {val!r}.")
            else:
                row[f] = fval
        else:
            if val is None or str(val).strip() == "":
                row[f] = np.nan  # missing categorical -> imputed
            else:
                row[f] = str(val).strip()

    return pd.DataFrame([row], columns=REQUIRED_FEATURES)


def predict_record(model: DelinquencyModel, record: dict, threshold: Optional[float] = None) -> dict:
    """Predict for a single record. Returns a dict with probability, prediction and validity."""
    df = _validate_single(record)
    proba = float(model.predict_proba(df)[0])
    thr = model.threshold if threshold is None else float(threshold)
    pred = int(proba >= thr)
    return {
        "valid": True,
        "probability": round(proba, 6),
        "prediction": pred,
        "threshold": thr,
        "delinquent": bool(pred),
    }


def predict_batch(model: DelinquencyModel, records: list[dict], threshold: Optional[float] = None) -> list[dict]:
    results = []
    for i, record in enumerate(records):
        try:
            out = predict_record(model, record, threshold=threshold)
            out["record_index"] = i
            results.append(out)
        except ValueError as exc:
            results.append({"record_index": i, "valid": False, "error": str(exc)})
    return results


def predict_csv(model: DelinquencyModel, input_path: str, output_path: str, threshold: Optional[float] = None):
    df_in = pd.read_csv(input_path)
    missing = [f for f in REQUIRED_FEATURES if f not in df_in.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    # Build a validated frame row by row; flag invalid rows.
    out_rows = []
    for i, row in df_in.iterrows():
        record = {f: row[f] for f in REQUIRED_FEATURES}
        try:
            res = predict_record(model, record, threshold=threshold)
            res["record_index"] = i
            if ID_COL in df_in.columns:
                res[ID_COL] = df_in.loc[i, ID_COL]
            out_rows.append(res)
        except ValueError as exc:
            out_rows.append({
                "record_index": i,
                "valid": False,
                "error": str(exc),
                ID_COL: df_in.loc[i, ID_COL] if ID_COL in df_in.columns else None,
            })

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(output_path, index=False, encoding="utf-8")
    return df_out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GELDIUM delinquency prediction")
    parser.add_argument("--model", default=str(BUNDLE_PATH), help="Path to model bundle (.joblib)")
    parser.add_argument("--input", help="Input CSV path for batch prediction")
    parser.add_argument("--output", help="Output CSV path for batch prediction")
    parser.add_argument("--json", help="JSON string or file path with a single record")
    parser.add_argument("--threshold", type=float, default=None, help="Decision threshold (default: from bundle)")
    args = parser.parse_args(argv)

    model = load_model(args.model)

    if args.json:
        # Try as file path first, then as raw JSON string.
        import os
        content = args.json
        if os.path.exists(args.json):
            with open(args.json, encoding="utf-8") as f:
                content = f.read()
        try:
            record = json.loads(content)
        except json.JSONDecodeError as exc:
            print(f"ERROR: invalid JSON: {exc}", file=sys.stderr)
            return 1
        try:
            out = predict_record(model, record, threshold=args.threshold)
            print(json.dumps(out, indent=2))
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.input and args.output:
        df_out = predict_csv(model, args.input, args.output, threshold=args.threshold)
        n_valid = int(df_out["valid"].sum()) if "valid" in df_out.columns else len(df_out)
        print(f"Wrote {len(df_out)} predictions to {args.output} (valid={n_valid})")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
