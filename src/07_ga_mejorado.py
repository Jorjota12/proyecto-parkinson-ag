"""Versión mejorada del algoritmo genético. Cambios respecto a 03_ga.py:
1) Aptitud más estable: validación cruzada por paciente repetida con 2 particiones distintas.
2) Se quitan antes las características casi idénticas (|correlación| > 0,95), usando solo el entrenamiento.
3) Clasificador más frenado: C = 0,001 (el mejor de la línea base), también en todas las comparaciones.
4) Revisión final: las 10 mejores soluciones se re-evalúan con 10 particiones nuevas y se elige la mejor."""
import os, random, sys, time
import numpy as np
import pandas as pd
from deap import base, creator, tools
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import matthews_corrcoef
from utils import cargar_datos, reparto_entrenamiento_prueba, metricas

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
TAM_POBLACION, GENERACIONES, P_CRUCE, P_MUT_BIT = 40, 100, 0.7, 0.003
P_INICIAL_UNOS, LAMBDA, TAM_TORNEO, N_ELITE = 0.05, 1.0, 2, 1
C_CLF, REPETICIONES, UMBRAL_CORR = 0.001, 2, 0.95

random.seed(SEED); np.random.seed(SEED)
df, X, y, grupos, sexo = cargar_datos()
nombres = np.array(X.columns); X = X.to_numpy(); P = X.shape[1]
i_ent, i_test = reparto_entrenamiento_prueba(X, y, grupos, semilla=SEED)
Xe, ye, ge = X[i_ent], y[i_ent], grupos[i_ent]
Xt, yt = X[i_test], y[i_test]

# 2) Quitar características casi idénticas (solo con el entrenamiento)
corr = np.abs(np.corrcoef(Xe, rowvar=False)); corr = np.nan_to_num(corr)
mantener = []
for j in range(P):
    if all(corr[j, k] <= UMBRAL_CORR for k in mantener):
        mantener.append(j)
mantener = np.array(mantener); Q = len(mantener); XeR = Xe[:, mantener]
print(f"Semilla {SEED}: {Q} de {P} características tras quitar las casi idénticas")

def modelo():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_CLF, max_iter=2000, class_weight="balanced"))

def mcc_cv(cols, semillas):
    notas = []
    for s in semillas:
        for a, b in StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=s).split(XeR, ye, ge):
            m = modelo().fit(XeR[a][:, cols], ye[a])
            notas.append(matthews_corrcoef(ye[b], m.predict(XeR[b][:, cols])))
    return float(np.mean(notas))

SEM_BUSQUEDA = [SEED + 1000 * r for r in range(REPETICIONES)]
cache = {}
def aptitud(ind):
    clave = tuple(ind)
    if clave not in cache:
        cols = np.flatnonzero(ind)
        cache[clave] = (-1.0,) if len(cols) == 0 else (mcc_cv(cols, SEM_BUSQUEDA) - LAMBDA * len(cols) / P,)
    return cache[clave]

creator.create("Aptitud", base.Fitness, weights=(1.0,))
creator.create("Individuo", list, fitness=creator.Aptitud)
tb = base.Toolbox()
tb.register("bit", lambda: int(random.random() < P_INICIAL_UNOS))
tb.register("individuo", tools.initRepeat, creator.Individuo, tb.bit, n=Q)
tb.register("poblacion", tools.initRepeat, list, tb.individuo)
tb.register("evaluate", aptitud)
tb.register("select", tools.selTournament, tournsize=TAM_TORNEO)
tb.register("mate", tools.cxOnePoint)
tb.register("mutate", tools.mutFlipBit, indpb=P_MUT_BIT)

pob = tb.poblacion(n=TAM_POBLACION)
for ind in pob: ind.fitness.values = tb.evaluate(ind)
t0 = time.time()
for g in range(GENERACIONES):
    elite = [tb.clone(i) for i in tools.selBest(pob, N_ELITE)]
    hijos = [tb.clone(i) for i in tb.select(pob, len(pob) - N_ELITE)]
    for a, b in zip(hijos[::2], hijos[1::2]):
        if random.random() < P_CRUCE:
            tb.mate(a, b); del a.fitness.values, b.fitness.values
    for h in hijos:
        tb.mutate(h); del h.fitness.values
    for h in hijos: h.fitness.values = tb.evaluate(h)
    pob = elite + hijos
print(f"Búsqueda: {time.time()-t0:.0f} s, {len(cache)} evaluaciones distintas")

# 4) Revisión final: las 10 mejores soluciones, con 10 particiones nuevas
top = sorted(cache.items(), key=lambda kv: kv[1][0], reverse=True)[:10]
SEM_REVISION = [SEED + 5000 + j for j in range(10)]
rev = [(mcc_cv(np.flatnonzero(k), SEM_REVISION) - LAMBDA * sum(k) / P, k) for k, _ in top]
nota_rev, mejor = max(rev, key=lambda r: r[0])
cols = mantener[np.flatnonzero(mejor)]; k = len(cols)
print(f"Solución elegida: {k} características. Aptitud en la búsqueda del mejor: {top[0][1][0]:.3f}. Tras la revisión: {nota_rev:.3f}")

def prueba(columnas, C=C_CLF):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")).fit(Xe[:, columnas], ye)
    return metricas(yt, m.predict(Xt[:, columnas]), m.decision_function(Xt[:, columnas]))
def prueba_pca(k):
    m = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=SEED), LogisticRegression(C=C_CLF, max_iter=2000, class_weight="balanced")).fit(Xe, ye)
    return metricas(yt, m.predict(Xt), m.decision_function(Xt))
rng = np.random.default_rng(SEED)
azar = pd.DataFrame([prueba(rng.choice(P, k, replace=False)) for _ in range(30)]).mean().to_dict()
mi = mutual_info_classif(StandardScaler().fit_transform(Xe), ye, random_state=SEED)
azarR = pd.DataFrame([prueba(mantener[rng.choice(Q, k, replace=False)]) for _ in range(30)]).mean().to_dict()
tabla = pd.DataFrame({"Algoritmo genético mejorado": prueba(cols), "PCA": prueba_pca(k), "Información mutua": prueba(np.argsort(mi)[::-1][:k]),
                      "Selección al azar (media de 30)": azar, "Azar entre las no redundantes (media de 30)": azarR,
                      "Todas (752)": prueba(np.arange(P))}).T
tabla["Nº variables"] = [k, k, k, k, k, P]
print(tabla.round(3).to_string())
os.makedirs("results/mejorada", exist_ok=True)
tabla.round(3).to_csv(f"results/mejorada/gam_prueba_comparacion_semilla{SEED}.csv")
pd.Series(nombres[cols]).to_csv(f"results/mejorada/gam_caracteristicas_elegidas_semilla{SEED}.csv", index=False, header=["caracteristica"])
