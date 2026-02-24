import argparse
import pandas as pd
import mlflow

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/titanic-all.csv")
parser.add_argument("--output", default="data/titanic-preprocessed.csv")
args = parser.parse_args()

cols = ['survived', 'pclass', 'sex', 'age']

with mlflow.start_run():

    mlflow.log_param("input", args.input)

    df = pd.read_csv(args.input)
    df.columns = df.columns.str.lower()
    df = df[cols].dropna()

    # Binary encoding
    df["sex"] = df["sex"].map({"male": 0, "female": 1})

    if df["sex"].isnull().any():
        raise ValueError("Unexpected values in sex column")

    df.to_csv(args.output, index=False)

    mlflow.log_artifact(args.output)
    mlflow.log_metric("rows_after_preprocess", len(df))
