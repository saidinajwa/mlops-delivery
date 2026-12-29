# Prédiction du retard de livraison

Données **simulées** (`data/generate_data.py`, 3000 lignes, graine 42).

    Données → Suivi MLflow → Registry + API → Docker → CI/CD

## Lancer en local (Python 3.12)

    pip install -r requirements-dev.txt
    python ci/entrainer_ci.py
    pytest -q
    docker compose -f docker/docker-compose.yml up --build

API : http://localhost:8000/docs — MLflow : http://localhost:5000
