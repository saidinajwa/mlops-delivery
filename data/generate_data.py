import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 3000
df = pd.DataFrame({
    "distance_km": rng.uniform(0.5, 20, n).round(1),
    "nb_articles": rng.integers(1, 11, n),
    "heure": rng.integers(8, 23, n),
    "pluie": rng.integers(0, 2, n),
    "livreurs_dispo": rng.integers(1, 16, n),
})
pointe = df.heure.isin([12, 13, 19, 20]).astype(int)
score = (0.25*df.distance_km + 0.1*df.nb_articles + 1.5*df.pluie
         + 1.5*pointe - 0.25*df.livreurs_dispo - 2)
df["retard"] = (rng.random(n) < 1/(1 + np.exp(-score))).astype(int)
df.to_csv("data/delivery_data.csv", index=False)
print("Taux de retard :", df.retard.mean())
