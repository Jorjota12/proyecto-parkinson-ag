"""Resume los resultados de varias semillas (cada semilla = otro reparto de
pacientes y otra ejecución del algoritmo genético)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import itertools
import numpy as np
import pandas as pd

SEMILLAS = [42, 1, 2, 3, 4]
tablas = []
for s in SEMILLAS:
    t = pd.read_csv(f"results/original/ga_prueba_comparacion_semilla{s}.csv", index_col=0)
    t["semilla"] = s
    tablas.append(t)
todo = pd.concat(tablas).reset_index(names="Método")

res = todo.groupby("Método", sort=False)[["MCC", "Exactitud equilibrada", "F1", "AUC", "Nº variables"]].agg(["mean", "std"]).round(3)
print("Media y desviación típica en", len(SEMILLAS), "semillas (prueba final):")
print(res.to_string())
res.to_csv("results/resumen_semillas.csv")

print("\nMCC por semilla:")
print(todo.pivot(index="semilla", columns="Método", values="MCC").round(3).to_string())

# Estabilidad (hipótesis H3): coincidencia entre las características elegidas
sel = {s: set(pd.read_csv(f"results/original/ga_caracteristicas_elegidas_semilla{s}.csv")["caracteristica"]) for s in SEMILLAS}
jac = [len(sel[a] & sel[b]) / len(sel[a] | sel[b]) for a, b in itertools.combinations(SEMILLAS, 2)]
print("\nTamaño de las selecciones:", {s: len(v) for s, v in sel.items()})
print(f"Índice de Jaccard entre selecciones (media de {len(jac)} pares): {np.mean(jac):.3f}")
