```sh
python3 -m venv .venv
source .venv/bin/activate

pip install mlflow # installs everything

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

```



```sh

# mlflow run . -e get_data
# mlflow run . -e split
# mlflow run . -e train

export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow run .

mlflow run . --experiment-name titanic
```

