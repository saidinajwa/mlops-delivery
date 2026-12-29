import os
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
NOM = "retard-livraison"

# meilleur run selon le F1 sur le test
run = mlflow.search_runs(experiment_names=[NOM], order_by=["metrics.test_f1 DESC"]).iloc[0]
version = mlflow.register_model(f"runs:/{run.run_id}/model", NOM).version
MlflowClient().set_registered_model_alias(NOM, "champion", version)
print("Champion : version", version, run["params.modele"])
