
```sh
python3 -m venv .venv
source .venv/bin/activate

pip install mlflow # installs everything

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 127.0.0.1 --port 5000

```



```sh

# mlflow run . -e get_data
# mlflow run . -e split
# mlflow run . -e train

export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow run .

mlflow run . --experiment-name titanic

mlflow run . -e train \
  -P model=rf \
  --experiment-name titano_rf

mlflow run . -e train \
  -P model=logreg_l1 \
  --experiment-name titano_logreg_l1
```


```sh
HOST_=http://localhost:8000

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 3,
    "sex": 1,
    "age": 21
  }'

```


## TODO:

With the latest Model Registry UI, you can use Model Aliases for flexible references to specific model versions, streamlining deployment in a given environment. Use Model Tags to annotate model versions with metadata, like the status of pre-deployment checks.
