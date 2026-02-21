import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--train_path", default="data/train.csv")
parser.add_argument("--test_path", default="data/test.csv")
args = parser.parse_args()

mlflow.set_experiment("titanic")

with mlflow.start_run():

    mlflow.log_params(vars(args))

    train = pd.read_csv(args.train_path)
    test = pd.read_csv(args.test_path)

    for df in (train, test):
        df["sex"] = df["sex"].map({"male": 1, "female": 0})

    X_train = train.drop("survived", axis=1)
    y_train = train["survived"]

    X_test = test.drop("survived", axis=1)
    y_test = test["survived"]

    models = {
        "rfc": RandomForestClassifier(max_depth=3, n_estimators=10, max_features=1),
        "dummy": DummyClassifier(),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)

        mlflow.log_metric(f"{name}_auc", auc)
        mlflow.sklearn.log_model(model, name)
