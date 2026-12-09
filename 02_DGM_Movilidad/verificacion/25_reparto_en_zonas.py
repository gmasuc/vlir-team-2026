"""
25_reparto_en_zonas.py — Prueba: reparto de la demanda dentro de cada zona por superficie (registro G50).

La línea base (G39) reparte los viajes de cada zona entre sus celdas de 500 m según los km de calles de OpenStreetMap
(G49), con el mismo peso para origen y destino. Aquí se cambia ese peso por la superficie de la celda y se compara.

Uso:    py verificacion/25_reparto_en_zonas.py
Salida: verificacion/resultados/25_reparto_en_zonas.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = AQUI / "resultados" / "25_reparto_en_zonas.csv"
_original = gp.armar_celdas


def por_superficie():
    zon, cel = _original()
    a = cel.geometry.area
    cel["peso"] = a / a.groupby(cel.zona_od).transform("sum")
    return zon, cel


def cerca_tranvia(ev):
    """parte de los viajes (orígenes) a <= 600 m de una parada del tranvía, con los pesos del evaluador."""
    _, cel = gp.armar_celdas()
    od = ev.odc.sum(axis=1)
    tr = ev.par[ev.par.parada.astype(str).str.startswith("T")]
    xy = np.c_[tr.x, tr.y]
    c = cel.geometry.centroid
    d = np.array([np.hypot(xy[:, 0] - p.x, xy[:, 1] - p.y).min() for p in c])
    cerca = pd.Series(d <= 600, index=cel.index)
    return float(od[cerca.reindex(od.index).fillna(False)].sum() / od.sum())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    filas, subidas = [], {}
    for nombre, f in [("calles (línea base)", _original), ("superficie", por_superficie)]:
        gp.armar_celdas = f
        ev = evm.Evaluador(bus_kmh=17.8)
        r = ev.evaluar()
        parte = cerca_tranvia(ev)
        ev.cerrar()
        t = r["totales"]
        subidas[nombre] = pd.Series(r["subidas"])
        filas.append({"reparto": nombre, "subidas": round(t["subidas"]), "tranvia_sub": round(t["subidas_tranvia"]),
                      "tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
                      "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2),
                      "origenes_a_600m_tranvia_%": round(100 * parte, 1)})
        print(filas[-1], flush=True)
    gp.armar_celdas = _original
    a, b = subidas.values()
    k = a.index.union(b.index)
    rho = spearmanr(a.reindex(k).fillna(0), b.reindex(k).fillna(0)).statistic
    d = pd.DataFrame(filas)
    d["spearman_subidas_por_linea_vs_base"] = [1.0, round(rho, 3)]
    d.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
