import os
import mlflow, mlflow.sklearn, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("retard-livraison")

df = pd.read_csv("data/delivery_data.csv")
X, y = df.drop(columns="retard"), df["retard"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

modeles = {
    "regression_logistique": make_pipeline(StandardScaler(), LogisticRegression()),
    "random_forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
}
for nom, modele in modeles.items():
    with mlflow.start_run(run_name=nom):
        modele.fit(X_train, y_train)
        mlflow.log_param("modele", nom)
        for partie, Xp, yp in [("train", X_train, y_train), ("test", X_test, y_test)]:
            pred = modele.predict(Xp)
            m = {f"{partie}_f1": f1_score(yp, pred),
                 f"{partie}_recall": recall_score(yp, pred),
                 f"{partie}_accuracy": accuracy_score(yp, pred)}
            mlflow.log_metrics(m)
            print(nom, {k: round(v, 3) for k, v in m.items()})
        mlflow.sklearn.log_model(modele, name="model", serialization_format="cloudpickle")
