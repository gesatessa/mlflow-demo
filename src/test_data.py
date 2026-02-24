import argparse
import pandas as pd
import mlflow

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/titanic-all.csv")
args = parser.parse_args()

cols = ['survived', 'pclass', 'sex', 'age']

with mlflow.start_run():

    mlflow.log_param("input", args.input)

    df = pd.read_csv(args.input)
    df.columns = df.columns.str.lower()

    # Column existence check
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        mlflow.log_param("validation_status", "failed_missing_columns")
        raise ValueError(f"Missing columns: {missing_cols}")

    # Domain check for pclass
    invalid_pclass = df[~df["pclass"].isin([1, 2, 3])]
    mlflow.log_metric("invalid_pclass_rows", len(invalid_pclass))

    if len(invalid_pclass) > 0:
        mlflow.log_param("validation_status", "failed_invalid_pclass")
        raise ValueError("Invalid pclass values detected")

    mlflow.log_param("validation_status", "passed")
