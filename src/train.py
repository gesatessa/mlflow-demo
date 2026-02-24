import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
import os

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV

from mlflow.tracking import MlflowClient

parser = argparse.ArgumentParser()
parser.add_argument("--train", default="data/train.csv")
parser.add_argument("--test", default="data/test.csv")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model", default="logreg")
args = parser.parse_args()


client = MlflowClient()

MODEL_NAME = "titanic_model"

def load_production_model():

    try:
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        if not versions:
            return None

        model_uri = versions[0].source
        return mlflow.pyfunc.load_model(model_uri)

    except:
        return None


with mlflow.start_run():

    mlflow.log_param("seed", args.seed)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    X_train = train.drop("survived", axis=1)
    y_train = train["survived"]

    X_test = test.drop("survived", axis=1)
    y_test = test["survived"]

    # ---------------- BASELINE ----------------
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_preds = baseline.predict(X_test)

    mlflow.log_metric("baseline_accuracy", accuracy_score(y_test, baseline_preds))

    # ---------------- TUNING ----------------
    if args.model == "logreg":
        model = LogisticRegression(random_state=args.seed)

        param_grid = {
            "C": [0.01, 0.1, 1, 10],
            "max_iter": [100, 200],
            "penalty": ["l2"],   # extendable
            "solver": ["lbfgs"],
        }

    elif args.model == "logreg_l1":
        model = LogisticRegression(random_state=args.seed)

        param_grid = {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l1"],
            "solver": ["liblinear"],   # required for L1
            "max_iter": [100, 200],
        }

    elif args.model == "rf":
        model = RandomForestClassifier(random_state=args.seed)

        param_grid = {
            "n_estimators": [10, 50],
            "max_depth": [None, 2, 5],
        }

    else:
        raise ValueError("Unsupported model")

    grid = GridSearchCV(model, param_grid, cv=5, scoring="accuracy")
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    preds = best_model.predict(X_test)

    # mlflow.log_param("best_C", grid.best_params_["C"])
    # mlflow.log_param("best_max_iter", grid.best_params_["max_iter"])
    mlflow.log_param("model", args.model)
    mlflow.log_params(grid.best_params_)

    model_accuracy = accuracy_score(y_test, preds)
    mlflow.log_metric("accuracy", model_accuracy)
    mlflow.log_metric("precision", precision_score(y_test, preds))
    mlflow.log_metric("recall", recall_score(y_test, preds))

    mlflow.sklearn.log_model(best_model, "model")

    # ---------------- MODEL COMPARISON ----------------
    champion_model = load_production_model()
    champion_accuracy = None

    if champion_model:
        champion_preds = champion_model.predict(X_test)
        champion_accuracy = accuracy_score(y_test, champion_preds)
        mlflow.log_metric("champion_accuracy", champion_accuracy)

    if champion_accuracy is None:
        should_promote = True
        promotion_reason = "no_existing_production_model"

    else:
        should_promote = model_accuracy > champion_accuracy
        promotion_reason = "beats_champion" if should_promote else "underperforms_champion"

    mlflow.log_param("should_promote", should_promote)
    mlflow.log_param("promotion_reason", promotion_reason)

    if should_promote:
        result = mlflow.register_model(
            model_uri=f"runs:/{mlflow.active_run().info.run_id}/model",
            name=MODEL_NAME
        )

        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=result.version,
            stage="Production"
        )

    # ---------------- ERROR ANALYSIS ----------------

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)

    cm_df = pd.DataFrame(
        cm,
        columns=["pred_0", "pred_1"],
        index=["actual_0", "actual_1"],
    )

    os.makedirs("analysis", exist_ok=True)

    cm_path = "analysis/confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    mlflow.log_artifact(cm_path)

    # Misclassified Samples
    results_df = X_test.copy()
    results_df["actual"] = y_test
    results_df["predicted"] = preds

    errors_df = results_df[results_df["actual"] != results_df["predicted"]]

    errors_path = "analysis/misclassified.csv"
    errors_df.to_csv(errors_path, index=False)

    mlflow.log_metric("misclassified_count", len(errors_df))
    mlflow.log_artifact(errors_path)

    # Optional: class-specific errors
    false_positives = len(errors_df[(errors_df.actual == 0)])
    false_negatives = len(errors_df[(errors_df.actual == 1)])

    mlflow.log_metric("false_positives", false_positives)
    mlflow.log_metric("false_negatives", false_negatives)
