"""Figura resumen de las 5 ablaciones: exactitud de validación por variante (2 semillas y su promedio)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMS = [("width", "Ancho (c1, c2)"), ("kernel", "Tamaño de kernel"), ("bn", "BatchNorm"),
        ("dropout", "Dropout"), ("augment", "Aumento de datos")]
AZUL, GRIS, TEXTO, TEXTO2 = "#257de0", "#666666", "#191919", "#666666"

# CNN base (16,32), 3×3, sin BN, p=0, sin aumento: se calcula con los datos de la ablación de ancho
_base = [r["val_acc"] for r in json.load(open("outputs/03_ablation_width.json", encoding="utf-8"))["resultados"] if r["variante"] == "(16,32)"]
BASE = float(np.mean(_base))

fig, axes = plt.subplots(1, 5, figsize=(11, 3.6), sharey=True, gridspec_kw={"width_ratios": [3, 2, 2, 3, 2]})
for ax, (fam, titulo) in zip(axes, FAMS):
    filas = json.load(open(f"outputs/03_ablation_{fam}.json", encoding="utf-8"))["resultados"]
    variantes = list(dict.fromkeys(r["variante"] for r in filas))
    for i, v in enumerate(variantes):
        vals = [r["val_acc"] for r in filas if r["variante"] == v]
        ax.scatter([i] * len(vals), vals, s=22, color=GRIS, zorder=2, linewidths=0)
        ax.scatter([i], [np.mean(vals)], s=70, color=AZUL, zorder=3, edgecolors="white", linewidths=1.5)
    ax.axhline(BASE, color=TEXTO2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(range(len(variantes)))
    ax.set_xticklabels([v.replace(" aumento", "\naumento") for v in variantes], fontsize=8.5, color=TEXTO)
    ax.set_xlim(-0.6, len(variantes) - 0.4)
    ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="both", colors=TEXTO2, length=0)
axes[0].set_ylabel("Exactitud de validación", fontsize=9, color=TEXTO)
axes[0].set_ylim(0.875, 0.912)
axes[0].text(-0.55, BASE + 0.0007, "CNN base", fontsize=8, color=TEXTO2)
from matplotlib.lines import Line2D
leyenda = [Line2D([], [], marker="o", ls="", color=GRIS, markersize=5, label="cada semilla (0 y 1)"),
           Line2D([], [], marker="o", ls="", color=AZUL, markersize=8, markeredgecolor="white", label="promedio"),
           Line2D([], [], color=TEXTO2, lw=1, ls=(0, (4, 3)), label="CNN base: (16,32), 3×3, sin BN, sin dropout, sin aumento")]
fig.legend(handles=leyenda, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("outputs/03_ablaciones_resumen.png", dpi=160)
print("ok")
