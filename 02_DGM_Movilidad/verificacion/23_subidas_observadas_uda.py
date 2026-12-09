"""
23_subidas_observadas_uda.py — Subidas observadas por línea y parada (Pozo y Valencia 2026) frente al grafo (registro G47).

Datos observados: tesis de Ingeniería Civil de la UDA (Pozo y Valencia, 2026), anexos 1–3: 371 buses registrados uno
por uno (hora, línea, subidas, bajadas, tiempo detenido) en 10 paradas de Pío Bravo, Tarqui y Presidente Córdova,
febrero y marzo de 2026, una hora por parada. Solo 9 de Octubre y Hospital Católico se contaron de 7:00 a 8:00, la
misma hora del grafo; las otras 8 son de mediodía o de la tarde.

Modelo: línea base G39, subidas y bajadas por línea y parada de 7:00 a 8:00
(`simulacion_sumo/red/tiempo_parada_demanda.csv`, que escribe `optimizacion/18_tiempo_parada.py`).

Emparejamiento (fijado antes de ver resultados, G47): cada parada de la tesis es un cruce de calles (capa OSM); para
cada línea observada se toma la parada del grafo de esa línea (cualquier sentido) más cercana al cruce y a <= 150 m.
Si no hay, el modelo vale 0. «100/8» se excluye.

Uso:    py verificacion/23_subidas_observadas_uda.py
Salida: verificacion/resultados/23_uda_registros.csv, 23_pares_linea_parada.csv, 23_paradas.csv,
        23_frecuencia.csv, 23_resumen.txt
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pypdf import PdfReader
from scipy.stats import spearmanr
from shapely.ops import unary_union

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "verificacion" / "resultados"
PDF = BASE / "referencias" / "Pozo_Valencia_2026_UDA_tiempo_detencion.pdf"
RADIO = 150.0

# (corredor, parada, franja, calle 1, calle 2) en el orden de los anexos 1-3; franjas de las Tablas 9-11
PARADAS = [
    ("Pío Bravo", "María Auxiliadora (PB)", "17:30-18:30", "Pío Bravo", "Padre Aguirre"),
    ("Pío Bravo", "9 de Octubre", "7:00-8:00", "Pío Bravo", "Mariano Cueva"),
    ("Pío Bravo", "Escuela Francisco Dávila", "17:40-18:40", "Pío Bravo", "Luis Cordero"),
    ("Pío Bravo", "Hospital Católico", "7:00-8:00", "Pío Bravo", "Manuel Vega"),
    ("Pío Bravo", "Estévez de Toral", "16:00-17:00", "Pío Bravo", "Estévez de Toral"),
    ("Tarqui", "Mercado 10 de Agosto", "17:30-18:30", "Tarqui", "Presidente Córdova"),
    ("Tarqui", "María Auxiliadora (Tarqui)", "12:30-13:30", "Tarqui", "Pío Bravo"),
    ("Presidente Córdova", "Parque UNE", "18:00-19:00", "Presidente Córdova", "Presidente Borrero"),
    ("Presidente Córdova", "Víctor J. Cuesta", "12:30-13:30", "Presidente Córdova", "Vargas Machuca"),
    ("Presidente Córdova", "San Francisco", "17:35-18:35", "Presidente Córdova", "Padre Aguirre"),
]
MISMA_HORA = ["9 de Octubre", "Hospital Católico"]


def leer_registros():
    """Registros bus por bus de los anexos 1-3 (páginas 93-101 de la tesis)."""
    txt = "\n".join((PdfReader(PDF).pages[i].extract_text() or "") for i in range(92, 101)).splitlines()
    rx = re.compile(r"^(\d{1,2}:\d{2}:\d{2})\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
    i, filas, totales = 0, [], []
    for linea in txt:
        if i >= len(PARADAS):
            break
        m = rx.match(linea.strip())
        if m:
            h, lin, s, ts, b, tb, dt = m.groups()
            c, p, f = PARADAS[i][:3]
            filas.append(dict(corredor=c, parada=p, franja=f, hora=h, linea=lin, sube=int(s), t_sube=int(ts),
                              baja=int(b), t_baja=int(tb), dt=int(dt)))
        elif linea.strip().startswith("Total"):
            totales.append([int(x) for x in linea.split()[1:]])
            i += 1
    d = pd.DataFrame(filas)
    # control: los totales de cada parada deben coincidir con la fila «Total» de la tesis
    chk = d.groupby("parada", sort=False)[["sube", "baja"]].sum().to_numpy()
    assert len(totales) == len(PARADAS) and all(
        (chk[k] == [totales[k][0], totales[k][2]]).all() for k in range(len(PARADAS))), "totales no coinciden"
    return d


def cruces():
    g = gpd.read_file(BASE / "datos" / "derivados" / "red_calles_osm.gpkg").to_crs(32717)
    nom = g["name"].fillna("")
    pts = {}
    for _, p, _, a, b in PARADAS:
        ga = unary_union(g[nom.str.contains(a, case=False, regex=False)].geometry)
        gb = unary_union(g[nom.str.contains(b, case=False, regex=False)].geometry)
        x = ga.intersection(gb)
        assert not x.is_empty, f"sin cruce {a} y {b}"
        pts[p] = x.centroid
    return pts


if __name__ == "__main__":
    obs = leer_registros()
    obs.to_csv(OUT / "23_uda_registros.csv", index=False, encoding="utf-8-sig")
    obs = obs[obs.linea != "100/8"]

    mod = pd.read_csv(BASE / "simulacion_sumo" / "red" / "tiempo_parada_demanda.csv", dtype={"parada": str})
    mod["linea"] = mod.id_ld.str.split("|").str[0]
    mod["sube_h"] = mod.sube_bus * mod.buses_h
    mod["baja_h"] = mod.baja_bus * mod.buses_h
    sp = pd.read_csv(BASE / "optimizacion" / "subidas_por_parada" / "subidas_por_parada.csv", dtype={"parada": str})
    xy = gpd.GeoDataFrame(sp[["parada", "nombre"]], geometry=gpd.points_from_xy(sp.lon, sp.lat), crs=4326).to_crs(32717)
    xy = xy.set_index("parada")
    mod = mod[mod.parada.isin(xy.index)].copy()
    mod["geom"] = xy.geometry.reindex(mod.parada).values
    mod["nombre"] = xy.nombre.reindex(mod.parada).values
    lineas_grafo = set(mod.linea)

    pts = cruces()
    pares = []
    for (c, p, f), g in obs.groupby(["corredor", "parada", "franja"], sort=False):
        for lin, gl in g.groupby("linea"):
            cand = mod[mod.linea == lin].copy()
            cand["dist"] = [pt.distance(pts[p]) for pt in cand.geom]
            cand = cand[cand.dist <= RADIO]
            fila = dict(corredor=c, parada=p, franja=f, misma_hora=p in MISMA_HORA, linea=lin,
                        buses_obs=len(gl), sube_obs=int(gl.sube.sum()), baja_obs=int(gl.baja.sum()),
                        linea_en_grafo=lin in lineas_grafo)
            if len(cand):
                b = cand.sort_values("dist").iloc[0]          # regla fijada: la más cercana, cualquier sentido
                fila.update(parada_grafo=b.parada, nombre_grafo=b.nombre, id_ld=b.id_ld, dist_m=round(b.dist),
                            sube_mod=round(b.sube_h, 1), baja_mod=round(b.baja_h, 1), buses_h_mod=b.buses_h)
            else:
                fila.update(parada_grafo=None, nombre_grafo="sin parada de la línea a <= 150 m", id_ld=None,
                            dist_m=None, sube_mod=0.0, baja_mod=0.0, buses_h_mod=None)
            pares.append(fila)
    pares = pd.DataFrame(pares)
    pares.to_csv(OUT / "23_pares_linea_parada.csv", index=False, encoding="utf-8-sig")

    par = pares.groupby(["corredor", "parada", "franja", "misma_hora"], sort=False).agg(
        lineas=("linea", "size"), sube_obs=("sube_obs", "sum"), sube_mod=("sube_mod", "sum"),
        baja_obs=("baja_obs", "sum"), baja_mod=("baja_mod", "sum"), sin_parada=("parada_grafo", lambda s: s.isna().sum())
    ).reset_index()
    par["dif_sube_%"] = (100 * (par.sube_mod / par.sube_obs - 1)).round(0)
    par.to_csv(OUT / "23_paradas.csv", index=False, encoding="utf-8-sig")

    # frecuencia: buses contados de 7:00 a 8:00 frente a los del grafo (intervalos del Escenario 0), para toda línea
    # cuyo recorrido del modelo pasa a <= 20 m del cruce (las que nadie contó cuentan con 0) y toda línea contada
    from shapely import wkt
    rec = pd.read_csv(BASE / "datos" / "derivados" / "lineas_recorrido.csv")
    rec = gpd.GeoDataFrame(rec, geometry=rec.wkt.map(wkt.loads), crs=32717)
    inter = pd.read_csv(BASE / "optimizacion" / "grafo_pasajeros" / "lineas.csv").set_index("id_ld").intervalo_min
    fr = []
    for p in MISMA_HORA:
        cont = obs[obs.parada == p].groupby("linea").size()
        pasa = rec[rec.geometry.distance(pts[p]) <= 20]
        mod_h = {str(r.linea): 60 / inter[r.id_ld] for _, r in pasa.iterrows() if r.id_ld in inter.index}
        for ln in sorted(set(mod_h) | set(cont.index), key=lambda x: (len(x), x)):
            fr.append(dict(parada=p, linea=ln, contados=int(cont.get(ln, 0)), buses_h_mod=mod_h.get(ln)))
    fr = pd.DataFrame(fr)
    fr["cumple_%"] = (100 * fr.contados / fr.buses_h_mod).round(0)
    fr.to_csv(OUT / "23_frecuencia.csv", index=False, encoding="utf-8-sig")

    def orden(d, a="sube_obs", b="sube_mod"):
        return spearmanr(d[a], d[b]).statistic if len(d) > 2 else np.nan

    mh = pares[pares.misma_hora]
    otras = pares[~pares.misma_hora].copy()
    # otras horas: parte de cada línea dentro de su parada (no depende del total de la hora)
    for col in ["sube_obs", "sube_mod"]:
        otras[col + "_parte"] = otras[col] / otras.groupby("parada")[col].transform("sum")
    pd.set_option("display.width", 250)
    lin = []
    lin.append("G47 — subidas observadas (Pozo y Valencia 2026) frente al grafo G39")
    lin.append(f"Registros: {len(obs)} buses (sin «100/8»); pares línea-parada: {len(pares)}; "
               f"sin parada del grafo a <= {RADIO:.0f} m: {pares.parada_grafo.isna().sum()} "
               f"(línea inexistente en el grafo: {(~pares.linea_en_grafo).sum()})")
    lin.append("")
    lin.append("(a) MISMA HORA, 7:00-8:00 (9 de Octubre y Hospital Católico)")
    lin.append(f"  orden de los pares línea-parada (subidas): {orden(mh):.2f}  (n = {len(mh)}; criterio >= 0.7)")
    lin.append(f"  orden de los pares línea-parada (bajadas): {orden(mh, 'baja_obs', 'baja_mod'):.2f}")
    sin0 = mh[mh.parada_grafo.notna()]
    lin.append(f"  orden solo con pares emparejados:          {orden(sin0):.2f}  (n = {len(sin0)})")
    for _, r in par[par.misma_hora].iterrows():
        lin.append(f"  {r.parada}: subidas obs {r.sube_obs} vs modelo {r.sube_mod:.0f} ({r['dif_sube_%']:+.0f} %); "
                   f"bajadas obs {r.baja_obs} vs modelo {r.baja_mod:.0f}")
    lin.append("")
    lin.append("(b) OTRAS HORAS (descriptivo, sin veredicto): parte de cada línea dentro de su parada")
    lin.append(f"  orden de las partes (todas las paradas juntas): "
               f"{orden(otras, 'sube_obs_parte', 'sube_mod_parte'):.2f} (n = {len(otras)})")
    for p, g in otras.groupby("parada", sort=False):
        lin.append(f"  {p}: orden {orden(g):.2f} (n = {len(g)}), subidas obs {g.sube_obs.sum()} "
                   f"vs modelo 7-8 h {g.sube_mod.sum():.0f}")
    lin.append("")
    lin.append("(c) FRECUENCIA 7:00-8:00: buses contados frente a buses por hora del grafo (Escenario 0)")
    for p, g in fr.groupby("parada", sort=False):
        en = g[g.buses_h_mod.notna()]
        fuera = ", ".join(g[g.buses_h_mod.isna()].linea)
        cero = ", ".join(en[en.contados == 0].linea)
        lin.append(f"  {p}: {en.contados.sum()} contados vs {en.buses_h_mod.sum():.1f} del grafo "
                   f"({100 * en.contados.sum() / en.buses_h_mod.sum():.0f} %) en las {len(en)} líneas que el modelo "
                   f"hace pasar; contadas pero no en el modelo: {fuera or 'ninguna'}; en el modelo sin contar: "
                   f"{cero or 'ninguna'}")
    txt = "\n".join(lin)
    (OUT / "23_resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print()
    print(pares[pares.misma_hora].drop(columns=["corredor", "franja", "misma_hora"]).to_string(index=False))
