#Resume la versión mejorada del algoritmo genético en las 5 semillas.
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import itertools
import numpy as np
import pandas as pd

SEM = [42, 1, 2, 3, 4]
t = pd.concat([pd.read_csv(f"results/mejorada/gam_prueba_comparacion_semilla{s}.csv", index_col=0).assign(semilla=s) for s in SEM]).reset_index(names="Método")
res = t.groupby("Método", sort=False)[["MCC", "Exactitud equilibrada", "F1", "AUC", "Nº variables"]].agg(["mean", "std"]).round(3)
print(res.to_string()); res.to_csv("results/resumen_semillas_mejorado.csv")
m = t.pivot(index="semilla", columns="Método", values="MCC").loc[[1, 2, 3, 4, 42]]
print("\nMCC por semilla:\n", m.round(3).to_string())
ga = m["Algoritmo genético mejorado"]
for c in m.columns:
    if c != "Algoritmo genético mejorado":
        d = ga - m[c]
        print(f"GA - {c}: media {d.mean():+.3f}, GA mejor en {(d>0).sum()} de 5")
sel = {s: set(pd.read_csv(f"results/mejorada/gam_caracteristicas_elegidas_semilla{s}.csv")["caracteristica"]) for s in SEM}
pares = list(itertools.combinations(SEM, 2))
obs = [len(sel[a] & sel[b]) / len(sel[a] | sel[b]) for a, b in pares]
rng = np.random.default_rng(0); azar = []
for a, b in pares:
    for _ in range(2000):
        A = set(rng.choice(530, len(sel[a]), replace=False)); B = set(rng.choice(530, len(sel[b]), replace=False))
        azar.append(len(A & B) / len(A | B))
print(f"\nJaccard observado {np.mean(obs):.3f} (mín {min(obs):.3f}, máx {max(obs):.3f}), esperado al azar (pool de 530) {np.mean(azar):.3f}")
print("Tamaños:", {s: len(v) for s, v in sel.items()})
