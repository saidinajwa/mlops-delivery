from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)
ok = {"distance_km": 12, "nb_articles": 3, "heure": 19, "pluie": 1, "livreurs_dispo": 4}

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict():
    r = client.post("/predict", json=ok)
    assert r.status_code == 200
    assert 0 <= r.json()["probabilite"] <= 1

def test_entree_invalide():
    assert client.post("/predict", json={**ok, "pluie": 5}).status_code == 422
