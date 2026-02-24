import os
import argparse
import zipfile
from urllib.request import urlretrieve
import mlflow

parser = argparse.ArgumentParser()
parser.add_argument("--output_dir", default="data")
args = parser.parse_args()

with mlflow.start_run():

    os.makedirs(args.output_dir, exist_ok=True)

    zip_path = os.path.join(args.output_dir, "titanic.zip")
    csv_path = os.path.join(args.output_dir, "titanic-all.csv")

    mlflow.log_param("output_dir", args.output_dir)

    urlretrieve(
        "https://www.kaggle.com/api/v1/datasets/download/yasserh/titanic-dataset",
        zip_path,
    )

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(args.output_dir)

    os.rename(
        os.path.join(args.output_dir, "Titanic-Dataset.csv"),
        csv_path,
    )

    mlflow.log_artifact(csv_path)
