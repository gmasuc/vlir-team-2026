"""
34_tablas_informe.py — Tablas y mapa del informe de validación de la línea base (v1.0 frente a v1.1).

Análisis descriptivo (10-12-2026). No cambia el modelo. Corre las dos versiones con las mismas entradas actuales:
  v1.0 = Evaluador(bus_kmh=17.8, theta=None)  (elección todo o nada, G39)
  v1.1 = Evaluador(bus_kmh=17.8)              (elección logit bus / tranvía, G54)
y guarda:
  resultados/34_lineas_v10_v11.csv   parte de cada línea: validaciones 2023 frente a v1.0 y v1.1 (métrica G-V1)
  resultados/34_cifras.csv           cifras de la red, la demanda y los resultados de cada versión
  analisis/informe/figuras/linea_base/f5_red.png   mapa de la red, las zonas y las celdas de demanda

Uso:    py verificacion/34_tablas_informe.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
evm = importlib.import_module("evaluador")
gp = evm.gp
OUT = AQUI / "resultados"
FIG = AQUI.parent / "analisis" / "informe" / "figuras" / "linea_base"


def por_linea(lin, sub):
    """igual que 06_validacion / 28_logit_control_lineas.gv1, pero devuelve la tabla completa."""
    lin = lin.copy()
    lin["subidas_h"] = lin.id_ld.map(sub).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum"), modo=("modo", "first")).reset_index()
    val["validaciones_dia"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["validaciones_dia"])
    val["mod_%"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs_%"] = 100 * val.validaciones_dia / val.validaciones_dia.sum()
    val["pequena"] = val["obs_%"] / 100 * val.subidas_h.sum() < 150
    val["error_%"] = 100 * (val["mod_%"] - val["obs_%"]) / val["obs_%"]
    return val


def correr(nombre, theta):
    ev = evm.Evaluador(bus_kmh=17.8, theta=theta)
    r = ev.evaluar()
    lin, G, odc = ev.lin, ev.G, ev.odc
    ev.cerrar()
    t = r["totales"]
    v = t["viajes"]
    tab = por_linea(lin, pd.Series(r["subidas"]))
    g = tab[~tab.pequena]
    e = g["error_%"].abs()
    cif = {
        "version": nombre,
        "subidas_h": round(t["subidas"]), "subidas_tranvia_h": round(t["subidas_tranvia"]),
        "tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
        "viajes_asignados_h": round(v), "subidas_por_viaje": round(t["subidas"] / v, 3),
        "caminar_min": round((t["acceso"] + t["caminar"]) / v, 2), "espera_min": round(t["espera"] / v, 2),
        "a_bordo_min": round(t["viaje"] / v, 2),
        "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / v, 2),
        "GV1_n": len(g), "GV1_spearman": round(g["mod_%"].corr(g["obs_%"], method="spearman"), 3),
        "GV1_pearson": round(g["mod_%"].corr(g["obs_%"]), 3),
        "GV1_dentro25_%": round(100 * (e < 25).mean()), "GV1_dentro50_%": round(100 * (e < 50).mean()),
        "GV1_error_mediano_%": round(e.median(), 1), "GV1_error_p75_%": round(e.quantile(.75), 1),
        "subidas_en_otra_linea_%": round(0.5 * (tab["mod_%"] - tab["obs_%"]).abs().sum(), 1),
    }
    red = {"lineas_bus": int(lin[lin.modo == "bus"].linea.nunique()), "recorridos": int(len(lin)),
           "paradas_fisicas": int(sum(1 for n in G.nodes if n[0] == "S")), "nodos": G.number_of_nodes(),
           "aristas": G.number_of_edges(), "celdas": int(odc.shape[0]),
           "viajes_matriz_h": round(float(odc.values.sum())), "viajes_misma_celda_h": round(ev.intrazonal)}
    return tab, cif, red, lin


def mapa(lin):
    par = gp.cargar_oferta()[1]
    zon, cel = gp.armar_celdas()
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    zon.boundary.plot(ax=ax, color="#bbbbbb", linewidth=0.6)
    cel.boundary.plot(ax=ax, color="#e3e3e3", linewidth=0.3)
    modo = lin.set_index("id_ld").modo
    for k, g in par.sort_values(["id_ld", "pos_m"]).groupby("id_ld"):
        tr = modo.get(k) == "tranvia"
        ax.plot(g.x, g.y, color="#f47230" if tr else "#257de0", linewidth=2.2 if tr else 0.7,
                alpha=1 if tr else 0.55, zorder=3 if tr else 2)
    pt = par.drop_duplicates("parada")
    ax.scatter(pt.x, pt.y, s=1.5, color="#1a3d5c", zorder=4)
    ax.plot([], [], color="#257de0", label="recorridos de bus (tramos rectos entre paradas)")
    ax.plot([], [], color="#f47230", linewidth=2.2, label="tranvía")
    ax.scatter([], [], s=6, color="#1a3d5c", label="paradas")
    ax.plot([], [], color="#bbbbbb", label="zonas de la matriz origen-destino (65)")
    ax.plot([], [], color="#d0d0d0", linewidth=0.5, label="celdas de demanda de 500 m")
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    ax.set_xlabel(""); ax.set_ylabel("")
    x0, y0, x1, y1 = par.x.min(), par.y.min(), par.x.max(), par.y.max()
    ax.set_xlim(x0 - 500, x1 + 500); ax.set_ylim(y0 - 500, y1 + 500)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([x1 - 2500, x1 - 500], [y0 - 200] * 2, color="k", linewidth=2)
    ax.text(x1 - 1500, y0 - 50, "2 km", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "f5_red.png", dpi=200)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    t10, c10, red, lin = correr("v1.0", None)
    t11, c11, _, _ = correr("v1.1", "defecto")
    tab = t10[["linea_esc0", "modo", "validaciones_dia", "obs_%", "pequena", "mod_%", "error_%"]].merge(
        t11[["linea_esc0", "mod_%", "error_%"]], on="linea_esc0", suffixes=("_v10", "_v11"))
    tab.round(2).sort_values("obs_%", ascending=False).to_csv(OUT / "34_lineas_v10_v11.csv", index=False,
                                                               encoding="utf-8-sig")
    cif = pd.DataFrame([c10, c11]).set_index("version").T
    cif = pd.concat([cif, pd.DataFrame({"v1.0": red, "v1.1": red})])
    cif.to_csv(OUT / "34_cifras.csv", encoding="utf-8-sig")
    print(cif.to_string())
    mapa(lin)
