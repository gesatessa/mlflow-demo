# import os
# import subprocess
# import argparse

# parser = argparse.ArgumentParser()
# parser.add_argument("--output_dir", default="data")
# args = parser.parse_args()

# os.makedirs(args.output_dir, exist_ok=True)

# subprocess.run(
#     "curl -L -o data/titanic.zip "
#     "https://www.kaggle.com/api/v1/datasets/download/yasserh/titanic-dataset",
#     shell=True,
#     check=True,
# )

# subprocess.run("unzip -o data/titanic.zip -d data", shell=True, check=True)
# os.rename("data/Titanic-Dataset.csv", "data/titanic-all.csv")


import os
import argparse
import zipfile
from urllib.request import urlretrieve

parser = argparse.ArgumentParser()
parser.add_argument("--output_dir", default="data")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

zip_path = os.path.join(args.output_dir, "titanic.zip")
csv_path = os.path.join(args.output_dir, "titanic-all.csv")

print("Downloading dataset...")
urlretrieve(
    "https://www.kaggle.com/api/v1/datasets/download/yasserh/titanic-dataset",
    zip_path,
)

print("Extracting...")
with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(args.output_dir)

os.rename(
    os.path.join(args.output_dir, "Titanic-Dataset.csv"),
    csv_path,
)

print("Done.")
