

```sh
# Build image
docker build -t titanic-inference:latest .

# Run locally
# docker run -e MODEL_NAME=titanic_model -p 8000:8000 titanic-inference:latest

export PROJECT_ROOT=$(pwd)
docker run \
  --network=host \
  -v $PROJECT_ROOT/mlartifacts:$PROJECT_ROOT/mlartifacts \
  -e MODEL_NAME=titanic_model \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  titanic-inference:latest

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"pclass":3,"sex":1,"age":25}'

```
