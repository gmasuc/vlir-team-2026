"""
Verificación 3: tramos de recorrido sin paradas en el grafo de pasajeros (hallazgo G15 del registro de decisiones).

Para cada recorrido, busca los tramos sin paradas en el grafo: antes de la primera, después de la última y entre dos
paradas seguidas a más de 1.5 km. Para cada tramo responde:
  - ¿la capa de paradas de la DGM (datos/GIS_Transporte/paradas.shp) tiene paradas a menos de 40 m de ese tramo?
    Si las tiene, faltan por el armado del grafo; si no, la capa tampoco tiene paradas ahí;
  - ¿cuántos puntos del recorrido municipal (Cuenca en Datos, abril de 2026) de esa línea quedaron sin ubicar?
    (datos/paradas_por_ubicar.xlsx)
  - ¿cuánta demanda vive cerca? Viajes por hora (origen + destino) de las celdas a menos de 600 m del tramo que no
    tienen ninguna parada del grafo a menos de 600 m.

Uso:  py verificacion/03_tramos_sin_paradas.py
Salida: verificacion/resultados/03_tramos_sin_paradas.csv y 03_resumen.txt
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.ops import substring

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
sys.path.insert(0, str(BASE / "optimizacion"))
OUT = AQUI / "resultados"
HUECO_M = 1500                     # dos paradas seguidas a más de esto = tramo sin paradas
CERCA_M = 40                       # misma tolerancia que el armado de paradas por línea
ACCESO_M = 600                     # la del grafo (02_grafo_pasajeros.py)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gp = importlib.import_module("02_grafo_pasajeros")
    lin, par = gp.cargar_oferta()
    capa = gpd.read_file(BASE / "datos" / "GIS_Transporte" / "paradas.shp").to_crs(32717)
    capa = capa[~capa.geometry.is_empty & capa.geometry.notna()]
    pts_capa = capa.geometry.centroid             # algunas son MultiPoint: se usa su centro
    capa_xy = np.c_[pts_capa.x, pts_capa.y]
    por_ubicar = pd.read_excel(BASE / "datos" / "paradas_por_ubicar.xlsx")
    lineas_pu = por_ubicar.lineas.astype(str).str.split(", ")
    zon, cel = gp.armar_celdas()
    odc = gp.demanda_celdas(gp.cargar_demanda(), cel)
    viajes_celda = odc.sum(axis=1) + odc.sum(axis=0) - 2 * np.diag(odc.values)
    cel_pt = cel.geometry.representative_point()
    cel_xy = np.c_[cel_pt.x, cel_pt.y]
    todas = par.drop_duplicates("parada")[["x", "y"]].to_numpy()
    d_parada = np.array([np.hypot(*(todas - p).T).min() for p in cel_xy])
    lejos = d_parada > ACCESO_M                              # celdas sin ninguna parada a menos de 600 m

    filas = []
    for r in lin.itertuples():
        g = par[par.id_ld == r.id_ld].sort_values("k")
        geo = wkt.loads(r.wkt)
        if geo.geom_type != "LineString":
            from shapely.ops import linemerge
            geo = linemerge(geo)
        if geo.geom_type != "LineString":
            continue
        pos = g.pos_m.to_numpy()
        huecos = [(0.0, pos[0], "inicio")] + [(a, b, "entre paradas") for a, b in zip(pos, pos[1:]) if b - a > HUECO_M] \
                 + [(pos[-1], geo.length, "final")]
        n_pu = int(lineas_pu.apply(lambda l: r.linea in l).sum())
        for a, b, donde in huecos:
            if b - a < 300:
                continue
            tramo = substring(geo, a, b)
            cerca = tramo.buffer(CERCA_M)
            n_capa = int(gpd.GeoSeries(gpd.points_from_xy(*capa_xy.T), crs=32717).within(cerca).sum())
            zona = tramo.buffer(ACCESO_M)
            dentro = np.array([zona.contains(gpd.points_from_xy([x], [y])[0]) for x, y in cel_xy])
            afect = dentro & lejos
            filas.append({"id_ld": r.id_ld, "donde": donde, "km": round((b - a) / 1000, 2),
                          "paradas_capa_DGM_a_40m": n_capa, "puntos_sin_ubicar_de_la_linea": n_pu,
                          "celdas_sin_parada_a_600m": int(afect.sum()),
                          "viajes_h_de_esas_celdas": round(float(viajes_celda[afect].sum()), 1)})
    t = pd.DataFrame(filas).sort_values("km", ascending=False)
    t.to_csv(OUT / "03_tramos_sin_paradas.csv", index=False, encoding="utf-8-sig")

    total = float(odc.values.sum())
    txt = [f"Tramos sin paradas de 300 m o más: {len(t)} en {t.id_ld.nunique()} recorridos; {t.km.sum():.0f} km en total.",
           f"  por ubicación: {t.groupby('donde').km.agg(['count', 'sum']).round(1).to_dict('index')}",
           f"Tramos donde la capa de la DGM SÍ tiene paradas a 40 m: {int((t.paradas_capa_DGM_a_40m > 0).sum())} "
           f"({t[t.paradas_capa_DGM_a_40m > 0].km.sum():.0f} km; {int(t.paradas_capa_DGM_a_40m.sum())} paradas de la capa).",
           f"Tramos donde la capa tampoco tiene paradas: {int((t.paradas_capa_DGM_a_40m == 0).sum())} "
           f"({t[t.paradas_capa_DGM_a_40m == 0].km.sum():.0f} km).",
           f"Celdas sin ninguna parada del grafo a menos de {ACCESO_M} m: {int(lejos.sum())} de {len(cel)}, con "
           f"{viajes_celda[lejos].sum():,.0f} viajes/h (origen + destino) de {2 * total:,.0f} "
           f"({100 * viajes_celda[lejos].sum() / (2 * total):.1f} %)."]
    (OUT / "03_resumen.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    print(t.head(20).to_string(index=False))
