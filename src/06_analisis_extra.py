"""Análisis adicionales para el artículo: estabilidad frente al azar,
familias de características elegidas y figuras del diagnóstico."""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import cargar_datos

SEMILLAS = [42, 1, 2, 3, 4]
df, X, y, grupos, sexo = cargar_datos()
nombres = list(X.columns)
P = len(nombres)

def familia(c):
    if c.startswith("tqwt"): return "TQWT"
    if c.startswith(("det_", "app_")): return "Wavelet"
    if c.startswith(("mean_", "std_")): return "MFCC"
    return "Otras"

sel = {s: set(pd.read_csv(f"results/original/ga_caracteristicas_elegidas_semilla{s}.csv")["caracteristica"]) for s in SEMILLAS}

# 1. Estabilidad: Jaccard observado frente al esperado con selecciones al azar
pares = list(itertools.combinations(SEMILLAS, 2))
obs = [len(sel[a] & sel[b]) / len(sel[a] | sel[b]) for a, b in pares]
rng = np.random.default_rng(0)
azar = []
for a, b in pares:
    for _ in range(2000):
        A = set(rng.choice(P, len(sel[a]), replace=False)); B = set(rng.choice(P, len(sel[b]), replace=False))
        azar.append(len(A & B) / len(A | B))
conteo = pd.Series([n for s in SEMILLAS for n in sel[s]]).value_counts()
print(f"Jaccard observado (media de {len(pares)} pares): {np.mean(obs):.3f}  (mín {min(obs):.3f}, máx {max(obs):.3f})")
print(f"Jaccard esperado con selecciones al azar: {np.mean(azar):.3f}")
print("Características elegidas en n de 5 ejecuciones:", conteo.value_counts().sort_index().to_dict())

# 2. Familias elegidas frente a su peso en el conjunto de datos
fam_total = pd.Series([familia(c) for c in nombres]).value_counts(normalize=True)
filas = []
for s in SEMILLAS:
    f = pd.Series([familia(c) for c in sel[s]]).value_counts(normalize=True)
    filas.append(f.reindex(fam_total.index).fillna(0))
fam = pd.DataFrame(filas, index=SEMILLAS)
resumen = pd.DataFrame({"En el dataset (%)": fam_total * 100, "Elegidas por el algoritmo, media (%)": fam.mean() * 100,
                        "Mín (%)": fam.min() * 100, "Máx (%)": fam.max() * 100}).round(1)
print(resumen.to_string())
resumen.to_csv("results/familias_elegidas.csv")

# 3. Figuras
d = pd.read_csv("results/diagnostico_sobreajuste.csv", index_col=0).loc["media"]
etiquetas = ["Algoritmo genético\nvalidación del algoritmo", "Algoritmo genético\notras particiones", "Algoritmo genético\nprueba final", "Azar\nvalidación", "Azar\nprueba final"]
valores = [d["GA validación (la que usa el algoritmo)"], d["GA validación (otras 10 particiones)"], d["GA prueba"], d["Azar validación"], d["Azar prueba"]]
col = ["#1f7a8c"] * 3 + ["#c75d2c"] * 2
fig, ax = plt.subplots(figsize=(8.5, 3.8))
b = ax.bar(range(5), valores, color=col)
for r, v in zip(b, valores): ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(range(5)); ax.set_xticklabels(etiquetas, fontsize=8); ax.set_ylabel("MCC (media de 5 repartos)"); ax.set_ylim(0, 0.75)
plt.tight_layout(); plt.savefig("figures/fig5_validacion_vs_prueba.png", dpi=200); plt.close()

filas = []
for s in SEMILLAS:
    t = pd.read_csv(f"results/original/ga_prueba_comparacion_semilla{s}.csv", index_col=0)
    filas.append(t["MCC"].rename(s))
m = pd.DataFrame(filas).loc[[1, 2, 3, 4, 42]]
mets = [("Algoritmo genético", "o", "#1f7a8c"), ("PCA", "s", "#6a4c93"), ("Información mutua", "^", "#2a9d8f"), ("Selección al azar (media de 30)", "x", "#c75d2c"), ("Todas (752, C=0,1)", "D", "#555555")]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, (n, mk, c) in enumerate(mets):
    ax.scatter(np.arange(5) + (i - 2) * 0.12, m[n].values, marker=mk, color=c, label=n.replace(" (media de 30)", ""), s=45)
ax.set_xticks(range(5)); ax.set_xticklabels([f"Semilla {s}" for s in m.index]); ax.set_ylabel("MCC en la prueba final")
ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12)); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("figures/fig6_mcc_por_semilla.png", dpi=200); plt.close()
