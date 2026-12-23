"""Figuras de la versión mejorada: comparación con la versión original y MCC por reparto."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEM = [1, 2, 3, 4, 42]
orig = {s: pd.read_csv(f"results/original/ga_prueba_comparacion_semilla{s}.csv", index_col=0)["MCC"] for s in SEM}
mej = {s: pd.read_csv(f"results/mejorada/gam_prueba_comparacion_semilla{s}.csv", index_col=0)["MCC"] for s in SEM}
metodos = ["Algoritmo genético", "PCA", "Información mutua", "Selección al azar", "Todas"]
fo = ["Algoritmo genético", "PCA", "Información mutua", "Selección al azar (media de 30)", "Todas (752, C=0,1)"]
fm = ["Algoritmo genético mejorado", "PCA", "Información mutua", "Selección al azar (media de 30)", "Todas (752)"]
Mo = np.array([[orig[s][n] for s in SEM] for n in fo]); Mm = np.array([[mej[s][n] for s in SEM] for n in fm])

# Figura 7: media ± desviación, versión original frente a mejorada
x = np.arange(len(metodos)); w = 0.38
fig, ax = plt.subplots(figsize=(8.5, 3.9))
ax.bar(x - w / 2, Mo.mean(1), w, yerr=Mo.std(1, ddof=1), capsize=3, color="#a9c4cb", label="Versión original (C = 0,1, unas 80 variables)")
ax.bar(x + w / 2, Mm.mean(1), w, yerr=Mm.std(1, ddof=1), capsize=3, color="#1f7a8c", label="Versión mejorada (C = 0,001, unas 50 variables)")
for i in range(len(metodos)):
    ax.text(x[i] - w / 2, 0.02, f"{Mo.mean(1)[i]:.2f}", ha="center", fontsize=8)
    ax.text(x[i] + w / 2, 0.02, f"{Mm.mean(1)[i]:.2f}", ha="center", fontsize=8, color="white")
ax.set_xticks(x); ax.set_xticklabels(metodos, fontsize=9); ax.set_ylabel("MCC en la prueba final (media ± desv. típica)")
ax.set_ylim(0, 0.75); ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("figures/fig7_original_vs_mejorada.png", dpi=200); plt.close()

# Figura 8: MCC por reparto en la versión mejorada
nombres = ["Algoritmo genético mejorado", "PCA", "Información mutua", "Selección al azar (media de 30)", "Todas (752)"]
etiq = ["Algoritmo genético mejorado", "PCA", "Información mutua", "Selección al azar", "Todas (752)"]
estilos = [("o", "#1f7a8c"), ("s", "#6a4c93"), ("^", "#2a9d8f"), ("x", "#c75d2c"), ("D", "#555555")]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, (n, e) in enumerate(zip(nombres, etiq)):
    ax.scatter(np.arange(5) + (i - 2) * 0.12, [mej[s][n] for s in SEM], marker=estilos[i][0], color=estilos[i][1], label=e, s=45)
ax.set_xticks(range(5)); ax.set_xticklabels([f"Semilla {s}" for s in SEM]); ax.set_ylabel("MCC en la prueba final")
ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12)); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("figures/fig8_mcc_por_semilla_mejorado.png", dpi=200); plt.close()
print("Original:", dict(zip(metodos, Mo.mean(1).round(3)))); print("Mejorada:", dict(zip(metodos, Mm.mean(1).round(3))))
