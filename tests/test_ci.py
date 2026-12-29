import mlflow.sklearn, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

def test_qualite_modele():
    df = pd.read_csv("data/delivery_data.csv")
    X, y = df.drop(columns="retard"), df["retard"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    modele = mlflow.sklearn.load_model("api/model")
    assert f1_score(y_test, modele.predict(X_test)) >= 0.75