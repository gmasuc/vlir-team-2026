"""
30_revision_recorridos.py — Diagnóstico G57: ¿los recorridos y paradas explican el error por línea de G-V1?

Error por línea = log(subidas del modelo / subidas observadas equivalentes), de 06_validacion.py grafo (línea base v1.1,
`resultados/06_detalle_pasajeros_linea.csv`). Medidas que no usan la demanda observada:
  M1 largo del grafo (ida + retorno) / (2 × km del Escenario 0)
  M2 paradas por km; parte de paradas con ubicación aproximada (G17)
  M3 demanda potencial: viajes 7-8 h con origen Y destino a <= 400 m de las paradas de la línea (directos posibles) y con
     origen O destino a <= 400 m (alcance); parte de cada línea en la suma de todas, frente a la parte observada
  M4 competencia: número medio de otras líneas que paran a <= 100 m de cada parada de la línea
Regla (fijada antes de ver los resultados, registro G57): causa probable si |Spearman| >= 0.5 con el error.

Uso:    py verificacion/30_revision_recorridos.py
Salida: verificacion/resultados/30_revision_recorridos.csv, 30_correlaciones.csv, 30_mapa_lineas_error.png
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"
R_ACCESO, R_COMP = 400.0, 100.0

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    v = pd.read_csv(OUT / "06_detalle_pasajeros_linea.csv", dtype={"linea_esc0": str})
    v = v[~v.pequena & (v.linea_esc0 != "4000")].copy()          # líneas de bus grandes (el tranvía aparte)
    v["error_log"] = np.log(v.subidas_h / v.obs_h_equiv)

    lin, par = gp.cargar_oferta()
    lin = lin[lin.modo == "bus"]
    par = par[par.id_ld.isin(lin.id_ld)].merge(lin[["id_ld", "linea_esc0", "largo_km"]], on="id_ld")
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")

    od = gp.cargar_demanda()
    _, cel = gp.armar_celdas()
    odc = gp.demanda_celdas(od, cel)
    c = cel.geometry.centroid
    cxy = pd.DataFrame({"x": c.x, "y": c.y}, index=cel.index).reindex(odc.index)
    arbol_c = cKDTree(cxy.values)
    M = odc.values
    tot = M.sum()

    arbol_p = cKDTree(par[["x", "y"]].values)
    filas = []
    for le, g in par.groupby("linea_esc0"):
        cerca = sorted(set(j for lst in arbol_c.query_ball_point(g[["x", "y"]].values, R_ACCESO) for j in lst))
        m = np.zeros(len(cxy), bool)
        m[cerca] = True
        directos = M[np.ix_(m, m)].sum()
        alcance = M[m, :].sum() + M[:, m].sum() - directos
        vec = arbol_p.query_ball_point(g[["x", "y"]].values, R_COMP)
        comp = np.mean([par.iloc[lst].linea_esc0.loc[lambda s: s != le].nunique() for lst in vec])
        km = lin[lin.linea_esc0 == le].largo_km.sum()
        filas.append({"linea_esc0": le, "km_grafo": round(km, 1),
                      "M1_largo_vs_esc0": round(km / (2 * e0.km.get(le, np.nan)), 2),
                      "M2_paradas_km": round(len(g) / km, 2),
                      "M2_aprox_%": round(100 * g.nombre.str.contains("aproximada").mean(), 1),
                      "M3_directos": directos, "M3_alcance": alcance,
                      "M4_competencia": round(comp, 2)})
    t = v.merge(pd.DataFrame(filas), on="linea_esc0", how="left")
    for k in ["M3_directos", "M3_alcance"]:
        t[k + "_parte_%"] = 100 * t[k] / t[k].sum()
        # cuánto se aleja la parte potencial de la observada (mismo signo que el error si la geografía lo explica)
        t[k + "_vs_obs_log"] = np.log(t[k + "_parte_%"] / t["obs_%"])
    t["mod_vs_potencial_log"] = np.log(t["mod_%"] / t["M3_directos_parte_%"])
    med = ["M1_largo_vs_esc0", "M2_paradas_km", "M2_aprox_%", "M4_competencia", "M3_directos_vs_obs_log",
           "M3_alcance_vs_obs_log"]
    cor = pd.DataFrame([{"medida": k, "spearman_con_error": round(spearmanr(t.error_log, t[k], nan_policy="omit").statistic, 2),
                         "causa_probable (|rho|>=0.5)": abs(spearmanr(t.error_log, t[k], nan_policy="omit").statistic) >= 0.5}
                        for k in med])
    cor.loc[len(cor)] = {"medida": "orden parte potencial (directos) vs observada",
                         "spearman_con_error": round(spearmanr(t["M3_directos_parte_%"], t["obs_%"]).statistic, 2),
                         "causa_probable (|rho|>=0.5)": None}
    cor.loc[len(cor)] = {"medida": "orden parte del modelo vs potencial (directos)",
                         "spearman_con_error": round(spearmanr(t["mod_%"], t["M3_directos_parte_%"]).statistic, 2),
                         "causa_probable (|rho|>=0.5)": None}
    t = t.sort_values("error_log")
    cols = ["linea_esc0", "subidas_h", "obs_h_equiv", "dif_rel_%", "error_log", "km_grafo", "M1_largo_vs_esc0",
            "M2_paradas_km", "M2_aprox_%", "M4_competencia", "obs_%", "mod_%", "M3_directos_parte_%",
            "M3_alcance_parte_%", "M3_directos_vs_obs_log"]
    t[cols].round(3).to_csv(OUT / "30_revision_recorridos.csv", index=False, encoding="utf-8-sig")
    cor.to_csv(OUT / "30_correlaciones.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t[cols].round(2).to_string(index=False))
    print()
    print(cor.to_string(index=False))

    # mapa de las 5 líneas con más error en cada sentido
    import matplotlib.pyplot as plt
    from shapely import wkt
    rec = pd.read_csv(gp.D / "derivados" / "lineas_recorrido.csv", dtype={"linea": str})
    rec = rec.merge(lin[["id_ld", "linea_esc0"]], on="id_ld")
    peores = list(t.linea_esc0.head(5)) + list(t.linea_esc0.tail(5)[::-1])
    fig, axs = plt.subplots(2, 5, figsize=(22, 9))
    fondo = [wkt.loads(w) for w in rec.wkt]
    for ax, le in zip(axs.flat, peores):
        for gg in fondo:
            for s in getattr(gg, "geoms", [gg]):
                ax.plot(*s.xy, c="#dddddd", lw=0.4, zorder=1)
        for _, r in rec[rec.linea_esc0 == le].iterrows():
            gg = wkt.loads(r.wkt)
            for s in getattr(gg, "geoms", [gg]):
                ax.plot(*s.xy, lw=1.6, zorder=2, c="#1f77b4" if r.sentido == "Ida" else "#ff7f0e")
        p = par[par.linea_esc0 == le]
        ap = p.nombre.str.contains("aproximada")
        ax.scatter(p.x[~ap], p.y[~ap], s=6, c="k", zorder=3)
        ax.scatter(p.x[ap], p.y[ap], s=10, c="r", zorder=3)
        f = t.set_index("linea_esc0").loc[le]
        ax.set_title(f"Línea {le}: modelo {f.subidas_h:.0f} / obs {f.obs_h_equiv:.0f} ({f['dif_rel_%']:+.0f} %)", fontsize=10)
        ax.set_xlim(p.x.min() - 800, p.x.max() + 800)
        ax.set_ylim(p.y.min() - 800, p.y.max() + 800)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Arriba: el modelo se queda corto. Abajo: el modelo se pasa. Azul ida, naranja retorno; "
                 "puntos negros paradas, rojos ubicación aproximada", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "30_mapa_lineas_error.png", dpi=110)
