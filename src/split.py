import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/titanic-preprocessed.csv")
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

with mlflow.start_run():

    mlflow.log_param("test_size", args.test_size)
    mlflow.log_param("seed", args.seed)

    df = pd.read_csv(args.input)

    train, test = train_test_split(
        df,
        test_size=args.test_size,
        stratify=df["survived"],
        random_state=args.seed,
    )

    os.makedirs("data", exist_ok=True)

    train_path = "data/train.csv"
    test_path = "data/test.csv"

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    mlflow.log_artifact(train_path)
    mlflow.log_artifact(test_path)
