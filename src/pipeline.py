# import mlflow
# import subprocess

# mlflow.set_experiment("titanic")

# with mlflow.start_run(run_name="full_pipeline"):

#     mlflow.log_param("pipeline", "get_data → split → train")

#     subprocess.run("python src/get_data.py", shell=True, check=True)
#     subprocess.run("python src/split.py", shell=True, check=True)
#     subprocess.run("python src/train.py", shell=True, check=True)

import mlflow
import subprocess

mlflow.log_param("pipeline", "get_data → split → train")

subprocess.run("python src/get_data.py", shell=True, check=True)
subprocess.run("python src/split.py", shell=True, check=True)
subprocess.run("python src/train.py", shell=True, check=True)