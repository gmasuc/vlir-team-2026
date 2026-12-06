"""
Verificación 4: mapa de los tramos sin paradas (hallazgo G15) y paradas candidatas de la capa de la DGM.

Para revisar a ojo, antes de decidir si se completan los huecos del grafo. En cada recorrido (Ida y Retorno):
  - línea gris: recorrido; tramos rojos: sin paradas en el grafo (≥ 300 m al inicio o al final, > 1.5 km entre paradas);
  - azul: paradas que hoy están en el grafo;
  - naranja: paradas de la capa de la DGM (paradas.shp) a menos de 40 m del recorrido que la capa asigna a ESA línea
    (columna l<línea> = 1) y no están en el grafo;
  - gris claro: paradas de la capa a menos de 40 m que la capa asigna a otras líneas.
Además cuenta, para todos los recorridos, cuántas paradas naranja hay dentro de los huecos.

Uso:  py verificacion/04_mapa_huecos.py [línea ...]      (por defecto 4 21 28 29)
Salida: verificacion/resultados/04_mapa_huecos_<línea>.png y 04_candidatas_por_recorrido.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.ops import linemerge, substring

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
sys.path.insert(0, str(BASE / "optimizacion"))
OUT = AQUI / "resultados"
HUECO_M, CERCA_M = 1500, 40


def huecos(pos, largo):
    h = [(0.0, pos[0])] + [(a, b) for a, b in zip(pos, pos[1:]) if b - a > HUECO_M] + [(pos[-1], largo)]
    return [(a, b) for a, b in h if b - a >= 300]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    elegidas = sys.argv[1:] or ["4", "21", "28", "29"]
    gp = importlib.import_module("02_grafo_pasajeros")
    lin, par = gp.cargar_oferta()
    capa = gpd.read_file(BASE / "datos" / "GIS_Transporte" / "paradas.shp").to_crs(32717)
    capa = capa[capa.geometry.notna() & ~capa.geometry.is_empty].copy()
    capa["geometry"] = capa.geometry.centroid
    capa["id2"] = capa.id2.astype(str)
    en_grafo = set(par.parada)

    filas, geo_de = [], {}
    for r in lin.itertuples():
        g = wkt.loads(r.wkt)
        g = linemerge(g) if g.geom_type != "LineString" else g
        if g.geom_type != "LineString":
            continue
        geo_de[r.id_ld] = g
        col = f"l{r.linea.lower()}"
        pos = par[par.id_ld == r.id_ld].sort_values("k").pos_m.to_numpy()
        cerca = capa[capa.within(g.buffer(CERCA_M))]
        de_linea = cerca[(cerca[col] == 1) if col in capa.columns else False] if col in capa.columns else cerca.iloc[0:0]
        hs = huecos(pos, g.length)
        en_hueco = de_linea.loc[np.array([any(a <= g.project(p) <= b for a, b in hs) for p in de_linea.geometry], dtype=bool)]
        en_hueco = en_hueco[~en_hueco.id2.isin(en_grafo)]
        filas.append({"id_ld": r.id_ld, "columna_capa": col if col in capa.columns else "no existe",
                      "km_huecos": round(sum(b - a for a, b in hs) / 1000, 1),
                      "paradas_capa_de_la_linea_en_huecos": len(en_hueco),
                      "paradas_capa_de_la_linea_a_40m_total": len(de_linea)})
    t = pd.DataFrame(filas)
    t.to_csv(OUT / "04_candidatas_por_recorrido.csv", index=False, encoding="utf-8-sig")
    print(t.sort_values("km_huecos", ascending=False).head(25).to_string(index=False))
    print(f"\nRecorridos con huecos: {(t.km_huecos > 0).sum()}; huecos sin ninguna parada de la línea en la capa: "
          f"{((t.km_huecos > 1) & (t.paradas_capa_de_la_linea_en_huecos == 0)).sum()} recorridos con > 1 km de hueco; "
          f"paradas candidatas en total: {t.paradas_capa_de_la_linea_en_huecos.sum()}")

    calles = gpd.read_file(BASE / "datos" / "derivados" / "red_calles_osm.gpkg").to_crs(32717)
    for L in elegidas:
        ids = [k for k in (f"{L}|Ida", f"{L}|Retorno") if k in geo_de]
        fig, axs = plt.subplots(1, len(ids), figsize=(7.5 * len(ids), 7.5))
        for ax, k in zip(np.atleast_1d(axs), ids):
            g = geo_de[k]
            col = f"l{L.lower()}"
            x0, y0, x1, y1 = g.buffer(400).bounds
            calles.cx[x0:x1, y0:y1].plot(ax=ax, color="#e3e3e3", lw=0.4, zorder=0)
            ax.plot(*g.xy, color="#888", lw=1.6, zorder=1)
            pos = par[par.id_ld == k].sort_values("k").pos_m.to_numpy()
            for a, b in huecos(pos, g.length):
                ax.plot(*substring(g, a, b).xy, color="#d62728", lw=3, alpha=0.6, zorder=2)
            cerca = capa[capa.within(g.buffer(CERCA_M))]
            otras = cerca[(cerca[col] != 1) & ~cerca.id2.isin(set(par[par.id_ld == k].parada))] if col in capa.columns else cerca
            ax.scatter(otras.geometry.x, otras.geometry.y, s=10, c="#bbbbbb", edgecolor="#777", lw=0.3, zorder=3,
                       label="capa DGM: de otras líneas")
            cand = cerca[(cerca[col] == 1) & ~cerca.id2.isin(set(par[par.id_ld == k].parada))] if col in capa.columns else cerca.iloc[0:0]
            ax.scatter(cand.geometry.x, cand.geometry.y, s=26, c="#ff7f0e", edgecolor="#333", lw=0.4, zorder=4,
                       label=f"capa DGM: de la línea {L}, no está en el grafo")
            p = par[par.id_ld == k]
            ax.scatter(p.x, p.y, s=22, c="#1f77b4", edgecolor="#fff", lw=0.4, zorder=5, label="paradas en el grafo")
            ini = g.coords[0]
            ax.annotate("inicio", ini, xytext=(8, 8), textcoords="offset points", fontsize=8, weight="bold")
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{k.replace('|', ' ')}: {len(p)} paradas en el grafo, {len(cand)} candidatas (naranja)\n"
                         "rojo: tramo sin paradas en el grafo", fontsize=10)
            ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(OUT / f"04_mapa_huecos_{L}.png", dpi=130)
        plt.close(fig)
        print("mapa", L)
