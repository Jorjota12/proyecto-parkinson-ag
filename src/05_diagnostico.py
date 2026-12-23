"""Diagnóstico: ¿el algoritmo genético se ajusta demasiado a la validación
con la que se puntúan las soluciones?
Para cada semilla compara el MCC de la validación cruzada interna (la que
usa el algoritmo) con el MCC de la prueba final, para la solución del
algoritmo genético y para selecciones al azar del mismo tamaño."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef
from utils import cargar_datos, reparto_entrenamiento_prueba

SEMILLAS = [42, 1, 2, 3, 4]
df, X, y, grupos, sexo = cargar_datos()
nombres = list(X.columns)
X = X.to_numpy()

def modelo():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))

def mcc_cv(Xe, ye, ge, cols, semilla_particion):
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=semilla_particion)
    notas = []
    for a, b in cv.split(Xe, ye, ge):
        m = modelo().fit(Xe[a][:, cols], ye[a])
        notas.append(matthews_corrcoef(ye[b], m.predict(Xe[b][:, cols])))
    return float(np.mean(notas))

def mcc_prueba(Xe, ye, Xt, yt, cols):
    m = modelo().fit(Xe[:, cols], ye)
    return matthews_corrcoef(yt, m.predict(Xt[:, cols]))

filas = []
for s in SEMILLAS:
    i_ent, i_test = reparto_entrenamiento_prueba(X, y, grupos, semilla=s)
    Xe, ye, ge = X[i_ent], y[i_ent], grupos[i_ent]
    Xt, yt = X[i_test], y[i_test]
    ga = [nombres.index(n) for n in pd.read_csv(f"results/original/ga_caracteristicas_elegidas_semilla{s}.csv")["caracteristica"]]
    k = len(ga)
    rng = np.random.default_rng(s)
    azar = [rng.choice(X.shape[1], k, replace=False) for _ in range(30)]
    filas.append({
        "semilla": s, "k": k,
        "GA validación (la que usa el algoritmo)": mcc_cv(Xe, ye, ge, ga, s),
        "GA validación (otras 10 particiones)": np.mean([mcc_cv(Xe, ye, ge, ga, 100 + j) for j in range(10)]),
        "Azar validación": np.mean([mcc_cv(Xe, ye, ge, c, s) for c in azar]),
        "GA prueba": mcc_prueba(Xe, ye, Xt, yt, ga),
        "Azar prueba": np.mean([mcc_prueba(Xe, ye, Xt, yt, c) for c in azar]),
    })
tabla = pd.DataFrame(filas).set_index("semilla")
tabla.loc["media"] = tabla.mean()
print(tabla.round(3).to_string())
tabla.round(3).to_csv("results/diagnostico_sobreajuste.csv")
