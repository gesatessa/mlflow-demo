import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/titanic-all.csv")
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

df = pd.read_csv(args.input)
df.columns = df.columns.str.lower()

cols = ['survived', 'pclass', 'sex', 'age']
df = df[cols]

train, test = train_test_split(
    df,
    test_size=args.test_size,
    stratify=df["survived"],
    random_state=args.seed,
)

os.makedirs("data", exist_ok=True)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

mlflow.log_artifact("data/train.csv")
mlflow.log_artifact("data/test.csv")
