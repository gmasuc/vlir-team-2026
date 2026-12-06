"""
Contraste de velocidades por avenida con una medición publicada (registro G30, 02-12-2026).

Fuente externa: Coello y Durán (2020), «Mapas de calor de velocidad de buses y taxis en el cantón Cuenca», Universidad
del Azuay (https://dspace.uazuay.edu.ec/handle/datos/9637), Tabla IV: velocidad de circulación de taxis con GPS
(ELM327 + Torque Pro, 16 taxis) por avenida, hora valle (10-12 h) y hora pico (18-20 h). Es velocidad de auto.

Para cada avenida se compara, ponderando por largo del tramo:
  - bus del grafo en la línea base (Escenario 0 × factor de 17.8 km/h, repartido según SUMO; sin B2);
  - velocidad del tráfico que usa el supuesto B2 (SUMO × factor de Google; velocidad_trafico_tramos.csv);
  - taxi medido en hora pico (UDA).
Un bus no puede ir más rápido que los autos de su calle (se detiene en paradas).

Cada tramo parada-parada se asigna a la calle de OSM más cercana a su punto medio (a menos de 25 m) y solo si
sus dos paradas también están a menos de 40 m de una calle con el mismo nombre.
Uso (desde 02_DGM_Movilidad): py verificacion/17_velocidad_por_avenida.py
Salida: verificacion/resultados/17_velocidad_por_avenida.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
import unicodedata
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"

# Tabla IV de la tesis UDA (taxis): avenida -> (valle, pico) km/h; clave = texto que debe aparecer en el nombre OSM
UDA_TAXI = {
    "10 de agosto": (35.45, 30.02), "12 de abril": (22.89, 18.96), "24 de mayo": (32.04, 26.58),
    "americas": (18.90, 15.71), "los andes": (28.04, 21.97), "benigno malo": (8.98, 6.31),
    "calle larga": (17.35, 11.94), "condamine": (7.61, 9.96), "don bosco": (26.08, 22.26),
    "espana": (24.22, 18.39), "verdeloma": (21.33, 16.14), "huayna": (23.62, 18.79), "avenida loja": (24.41, 18.84),
    "uhle": (25.80, 20.28), "ordonez lasso": (34.12, 27.96), "canaris": (27.62, 21.57), "1 de mayo": (33.81, 24.40),
    "pumapungo": (31.73, 25.13), "remigio crespo": (18.48, 15.48), "solano": (21.73, 18.71),
}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return s.replace("º", "").replace("°", "").replace("primero", "1").replace(" del ", " de ")


def avenida(nombre):
    n = norm(nombre)
    for k in UDA_TAXI:
        if k == "avenida loja":
            if n in ("avenida loja", "av. loja", "av loja") or n.startswith("avenida loja"):
                return k
        elif k in n:
            return k
    return None


def main():
    evm._sin_ahorro_de_energia()
    gp.BUS_TRAFICO = False
    gp.LIMITE_UDA = False                 # compara el grafo antes del límite G32 (que sale de este contraste)
    ev = evm.Evaluador(procesos=1, bus_kmh=17.8)
    ev.cerrar()
    par = ev.par.set_index(["id_ld", "k"])
    filas = []
    for a, b, e in ev.G.edges(data=True):
        if e.get("tipo") != "viajar" or e["id_ld"].startswith("RUTA TRANVIA"):
            continue
        k, i = e["id_ld"], e["tramo"]
        r, s = par.loc[(k, i)], par.loc[(k, i + 1)]
        largo = s.pos_m - r.pos_m
        if largo <= 0 or e["min_real"] <= 0:
            continue
        filas.append({"id_ld": k, "a": r.parada, "b": s.parada, "x1": r.x, "y1": r.y, "x2": s.x, "y2": s.y,
                      "largo_m": largo, "bus_kmh": largo / 1000 / (e["min_real"] / 60)})
    t = pd.DataFrame(filas)
    traf = pd.read_csv(BASE / "optimizacion" / "grafo_pasajeros" / "velocidad_trafico_tramos.csv",
                       dtype={"a": str, "b": str})
    t = t.merge(traf[["id_ld", "a", "b", "kmh_trafico_google"]], on=["id_ld", "a", "b"], how="left")

    calles = gpd.read_file(gp.D / "derivados" / "red_calles_osm.gpkg").to_crs(32717)
    calles = calles[calles["name"].notna()].copy()
    calles["av"] = calles["name"].map(avenida)
    calles = calles[calles.av.notna()][["av", "geometry"]]
    sidx = calles.sindex

    def cerca(x, y, dist):
        p = Point(x, y)
        idx = list(sidx.intersection(p.buffer(dist).bounds))
        if not idx:
            return {}
        c = calles.iloc[idx]
        d = c.geometry.distance(p)
        c = c[d < dist]
        return dict(zip(c.av, d[d < dist]))

    asig = []
    for r in t.itertuples():
        m = cerca((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, 25)
        if not m:
            asig.append(None)
            continue
        av = min(m, key=m.get)
        ok = av in cerca(r.x1, r.y1, 40) and av in cerca(r.x2, r.y2, 40)
        asig.append(av if ok else None)
    t["avenida"] = asig
    t = t[t.avenida.notna()]
    t[["id_ld", "a", "b", "avenida", "largo_m", "bus_kmh"]].to_csv(OUT / "17_tramos_avenida.csv", index=False, encoding="utf-8-sig")

    def pond(g, col):
        g = g.dropna(subset=[col])
        if g.empty:
            return np.nan
        return g.largo_m.sum() / (g.largo_m / g[col]).sum()        # media armónica ponderada (velocidad de recorrido)

    res = []
    for av, g in t.groupby("avenida"):
        res.append({"avenida": av, "tramos": len(g), "km_bus": round(g.largo_m.sum() / 1000, 1),
                    "bus_grafo_kmh": pond(g, "bus_kmh"), "trafico_b2_kmh": pond(g, "kmh_trafico_google"),
                    "taxi_uda_pico_kmh": UDA_TAXI[av][1], "taxi_uda_valle_kmh": UDA_TAXI[av][0]})
    d = pd.DataFrame(res).sort_values("km_bus", ascending=False)
    d["bus/taxi_pico"] = d.bus_grafo_kmh / d.taxi_uda_pico_kmh
    d["b2/taxi_pico"] = d.trafico_b2_kmh / d.taxi_uda_pico_kmh
    d.round(2).to_csv(OUT / "17_velocidad_por_avenida.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(d.round(2).to_string(index=False))
    w = d.km_bus
    print("ponderado por km: bus/taxi", round((d["bus/taxi_pico"] * w).sum() / w.sum(), 2),
          " b2/taxi", round((d["b2/taxi_pico"] * w).sum() / w[d["b2/taxi_pico"].notna()].sum(), 2))
    print("Spearman b2 vs taxi:", round(d.trafico_b2_kmh.corr(d.taxi_uda_pico_kmh, method="spearman"), 2),
          " bus vs taxi:", round(d.bus_grafo_kmh.corr(d.taxi_uda_pico_kmh, method="spearman"), 2))


if __name__ == "__main__":
    main()
