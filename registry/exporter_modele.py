import os, shutil
import mlflow, mlflow.sklearn

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
modele = mlflow.sklearn.load_model("models:/retard-livraison@champion")
shutil.rmtree("api/model", ignore_errors=True)
mlflow.sklearn.save_model(modele, "api/model", serialization_format="cloudpickle")
print("Modèle exporté dans api/model")
