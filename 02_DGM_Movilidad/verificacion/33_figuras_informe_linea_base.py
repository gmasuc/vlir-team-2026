"""
33_figuras_informe_linea_base.py — Figuras del informe técnico de la línea base v1.1.

Entradas (verificacion/resultados/): 06_detalle_pasajeros_linea.csv (validación G-V1 de la v1.1),
14_morris_v4_resultados.csv (Morris v4), 32_evolucion_versiones.csv (si existe: evolución y ablación).
Salida: analisis/informe/figuras/linea_base/f1_evolucion.png, f2_lineas.png, f3_morris.png, f4_ablacion.png

Uso:  py verificacion/33_figuras_informe_linea_base.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"
FIG = AQUI.parent / "analisis" / "informe" / "figuras" / "linea_base"
FIG.mkdir(parents=True, exist_ok=True)
AZUL, NARANJA = "#257de0", "#f47230"
TXT, TXT2, GRID, BANDA = "#191919", "#666666", "#e6e6e6", "#eeeeee"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlecolor": TXT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})


def f2_lineas():
    d = pd.read_csv(RES / "06_detalle_pasajeros_linea.csv", dtype={"linea_esc0": str})
    g, p = d[~d.pequena], d[d.pequena]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    x = np.linspace(0, 7.5, 50)
    ax.fill_between(x, 0.75 * x, 1.25 * x, color=BANDA, lw=0, label="±25 % (criterio TAG)")
    ax.plot(x, x, color="#999999", lw=1, ls="--")
    ax.scatter(g["obs_%"], g["mod_%"], s=34, color=AZUL, edgecolor="white", linewidth=1.2, zorder=3,
               label="líneas grandes (≥ 150 pas/h)")
    ax.scatter(p["obs_%"], p["mod_%"], s=34, facecolor="white", edgecolor=AZUL, linewidth=1.2, zorder=3,
               label="líneas pequeñas (sin criterio)")
    for r in g.itertuples():
        if abs(r[8]) > 40 or r.linea_esc0 in ("4000",):
            nombre = "tranvía" if r.linea_esc0 == "4000" else r.linea_esc0
            ax.annotate(nombre, (r[5], r[4]), xytext=(4, 3), textcoords="offset points", fontsize=8, color=TXT)
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 7.5)
    ax.set_xlabel("parte observada de las validaciones (%), Escenario 0 / Movilízate 2023")
    ax.set_ylabel("parte de las subidas en el modelo (%), 7:00–8:00")
    ax.set_title("Reparto entre líneas, línea base v1.1 (G-V1)", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(FIG / "f2_lineas.png")
    plt.close(fig)


def f3_morris():
    m = pd.read_csv(RES / "14_morris_v4_resultados.csv")
    nombres = {"peso_espera": "peso espera", "peso_tranvia": "peso tranvía", "b2_trafico": "B2 tráfico",
               "pen_subida_min": "castigo subida", "celda_m": "celda", "peso_caminar": "peso caminata",
               "acceso_m": "acceso", "cv_bus_factor": "irregularidad", "caminar_kmh": "vel. a pie",
               "bus_kmh": "vel. bus", "reparto_sumo": "reparto SUMO", "rodeo": "rodeo",
               "transbordo_m": "transbordo a pie"}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, (col, sig, tit, uni) in zip(axs, [("mu*_tranvia_%", "sigma_tranvia_%", "Uso del tranvía", "puntos de %"),
                                             ("mu*_puerta_min", "sigma_puerta_min", "Tiempo puerta a puerta", "min")]):
        ax.scatter(m[col], m[sig], s=34, color=AZUL, edgecolor="white", linewidth=1.2, zorder=3)
        top = m.sort_values(col, ascending=False).head(6)
        for r in top.itertuples():
            off = {("mu*_tranvia_%", "b2_trafico"): (-58, -3), ("mu*_puerta_min", "cv_bus_factor"): (-40, 8),
                   ("mu*_puerta_min", "rodeo"): (4, -11)}.get((col, r.factor), (4, 3))
            ax.annotate(nombres.get(r.factor, r.factor), (m.loc[r.Index, col], m.loc[r.Index, sig]),
                        xytext=off, textcoords="offset points", fontsize=8, color=TXT)
        lim = max(m[col].max(), m[sig].max()) * 1.15
        ax.plot([0, lim], [0, lim], color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(f"μ* (efecto medio absoluto, {uni})")
        ax.set_ylabel(f"σ (interacción / no linealidad, {uni})")
        ax.set_title(tit, loc="left")
    fig.suptitle("Morris v4 (13 factores, r = 10, 140 evaluaciones)", x=0.01, ha="left", fontsize=9, color=TXT2)
    fig.tight_layout()
    fig.savefig(FIG / "f3_morris.png")
    plt.close(fig)


def f1_f4():
    f = RES / "32_evolucion_versiones.csv"
    if not f.exists():
        print("falta 32_evolucion_versiones.csv: f1 y f4 no se dibujan")
        return
    d = pd.read_csv(f)
    a = d[d.parte == "A"].reset_index(drop=True)
    etiquetas = ["P0\n16-11", "P1\nG24", "P2\nG27", "P3\nG32", "P4\nG36", "P5\nG38\n(v1.0)", "P6\nG54\n(v1.1)"]
    paneles = [("tranvia_%", "Uso del tranvía (% de subidas)", (4.6, 6.2)),
               ("GV1_orden", "Orden entre líneas (Spearman, G-V1)", (0.7, None)),
               ("GV1_dentro25_%", "Líneas grandes a < 25 % (%)", (95, None)),
               ("puerta_min", "Tiempo puerta a puerta (min)", None)]
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.4))
    x = np.arange(len(a))
    for ax, (col, tit, ref) in zip(axs.flat, paneles):
        if ref and ref[1]:
            ax.axhspan(ref[0], ref[1], color=BANDA, lw=0)
            ax.text(x[-1] + 0.3, (ref[0] + ref[1]) / 2, "banda\nobservada", fontsize=7, color=TXT2, va="center")
        elif ref:
            ax.axhline(ref[0], color="#999999", lw=0.8, ls="--")
            ax.text(0, ref[0], " umbral", fontsize=7, color=TXT2, va="bottom")
        ax.plot(x, a[col], color=AZUL, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
        for xi, v in zip(x, a[col]):
            ax.annotate(f"{v:g}", (xi, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7,
                        color=TXT)
        ax.set_xticks(x, etiquetas, fontsize=7)
        ax.set_title(tit, loc="left")
        ax.margins(y=0.2)
    fig.suptitle("Efecto acumulado de cada decisión, con las mismas entradas (red S19)", x=0.01, ha="left",
                 fontsize=9, color=TXT2)
    fig.tight_layout()
    fig.savefig(FIG / "f1_evolucion.png")
    plt.close(fig)

    b = d[d.parte == "B"].reset_index(drop=True)
    base = a.iloc[-1]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    nombres = [v.replace("v1.1 sin ", "sin ") for v in b.variante]
    for ax, (col, tit) in zip(axs, [("tranvia_%", "Δ tranvía (puntos de %)"), ("GV1_orden", "Δ orden G-V1"),
                                   ("puerta_min", "Δ puerta a puerta (min)")]):
        dv = b[col] - base[col]
        ax.barh(np.arange(len(b)), dv, color=[AZUL if v >= 0 else NARANJA for v in dv], height=0.6)
        ax.axvline(0, color="#999999", lw=0.8)
        for i, v in enumerate(dv):
            ax.text(v, i, f" {v:+.2f} " if col != "GV1_orden" else f" {v:+.3f} ", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7, color=TXT)
        ax.set_title(tit, loc="left")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.35)
    axs[0].set_yticks(np.arange(len(b)), nombres, fontsize=7.5)
    axs[0].invert_yaxis()
    fig.suptitle("Ablación inversa: v1.1 quitando una decisión cada vez", x=0.01, ha="left", fontsize=9, color=TXT2)
    fig.tight_layout()
    fig.savefig(FIG / "f4_ablacion.png")
    plt.close(fig)


if __name__ == "__main__":
    f2_lineas()
    f3_morris()
    f1_f4()
    print("figuras en", FIG)
