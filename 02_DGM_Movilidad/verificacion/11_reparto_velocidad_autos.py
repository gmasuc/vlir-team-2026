"""
Verificación 11: opción A (aprobada por Pedro el 19-11-2026, como prueba): repartir la velocidad del bus por calle
según la velocidad del TRÁFICO (todos los vehículos) en el simulador, en lugar de la velocidad del bus de parada a
parada en SUMO. El tiempo total de cada línea sigue siendo el observado del Escenario 0.

Por qué: el bus circula en el mismo tráfico que los autos, así que se frena donde ellos se frenan. Con el reparto
actual (G3), el bus del grafo va más rápido que el auto según Google en 19 de 19 trayectos (10_velocidad_bus_corredor.py)
porque la demora del bus en SUMO queda fuera de los tramos de parada a parada (H2).

Cómo:
- velocidad del tráfico en cada tramo de calle de 7:00 a 8:00 (aristas_todos.xml del modelo calibrado);
- para cada línea, el recorrido de SUMO entre dos de sus paradas: largo total / tiempo total del tráfico;
- cada tramo del grafo toma el valor del intervalo de SUMO que contiene su punto medio (por posición en la línea);
- se normaliza en cada línea para que el tiempo total siga siendo el observado (como factores_sumo) y se limita a
  0.4-2 veces la mediana, igual que hoy.
Es una prueba: no cambia el modelo hasta que Pedro lo decida.

Uso:    py verificacion/11_reparto_velocidad_autos.py
Salida: verificacion/resultados/11_opcion_a.csv, 11_coherencia_google.csv y 11_resumen.txt
Autor:  Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
sys.path.insert(0, str(BASE / "optimizacion"))
sys.path.insert(0, str(BASE / "simulacion_sumo"))
sys.path.insert(0, str(AQUI))
OUT = AQUI / "resultados"
RUN = BASE / "simulacion_sumo" / "buses" / "calibrada_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc"


def velocidad_trafico():
    """largo (m) y tiempo (s) de cada tramo de calle para el tráfico de 7:00 a 8:00."""
    out = {}
    for _, el in ET.iterparse(RUN / "aristas_todos.xml"):
        if el.tag == "edge" and el.get("traveltime") and float(el.get("entered") or 0) > 0:
            tt, v = float(el.get("traveltime")), float(el.get("speed"))
            if tt > 0 and v > 0:
                out[el.get("id")] = (v * tt, tt)
        el.clear()
    return out


def intervalos_por_linea(par, trafico):
    """{id_ld: [(pos_a, pos_b, km/h del tráfico)]} entre paradas seguidas del recorrido de SUMO."""
    pos = par.set_index(["id_ld", "parada"]).pos_m
    out = {}
    raiz = ET.parse(RUN / "buses.rou.xml").getroot()
    for ruta in raiz.iter("route"):
        rid = ruta.get("id")
        if "TRANVIA" in rid:
            continue
        k = "|".join(rid[1:].rsplit("_", 1))
        aristas = ruta.get("edges").split()
        idx = {e: i for i, e in enumerate(aristas)}
        paradas = []
        for st in ruta.iter("stop"):
            m = re.match(r"^pa(.+?)_([^_]*)_\d+$", st.get("busStop"))
            if m and m.group(2) in idx and (k, m.group(1)) in pos.index:
                paradas.append((pos[(k, m.group(1))], idx[m.group(2)]))
        filas = []
        for (pa, ia), (pb, ib) in zip(paradas, paradas[1:]):
            if pb <= pa or ib < ia:
                continue
            tramos = [trafico[e] for e in aristas[ia:ib + 1] if e in trafico]
            if tramos:
                largo, tiempo = sum(t[0] for t in tramos), sum(t[1] for t in tramos)
                filas.append((pa, pb, 3.6 * largo / tiempo))
        if filas:
            out[k] = filas
    return out


def factores_trafico(par, inter):
    """como gp.factores_sumo, pero con la velocidad del tráfico en el tramo."""
    out = {}
    for k, g in par.sort_values(["id_ld", "k"]).groupby("id_ld"):
        if k not in inter:
            continue
        iv = inter[k]
        p, m = list(g.parada), list(g.pos_m)
        crudo = []
        for a, b, ma, mb in zip(p, p[1:], m, m[1:]):
            mid = (ma + mb) / 2
            dentro = [v for pa, pb, v in iv if pa <= mid <= pb]
            v = dentro[0] if dentro else min(iv, key=lambda t: min(abs(t[0] - mid), abs(t[1] - mid)))[2]
            crudo.append(((k, a, b), mb - ma, v))
        med = np.median([v for _, _, v in crudo])
        tramos = [(c, d, float(np.clip(v, 0.4 * med, 2.0 * med))) for c, d, v in crudo]
        media = sum(d for _, d, _ in tramos) / sum(d / s for _, d, s in tramos)
        out.update({c: s / media for c, _, s in tramos})
    return out


def validacion(ev, r, gp):
    L = ev.lin.copy()
    L["subidas_h"] = L.id_ld.map(r["subidas"]).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = L.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs"] = 100 * val.dem / val.dem.sum()
    g = val[val.obs / 100 * val.subidas_h.sum() >= 150]
    return {"tranvia_%": round(val.set_index("linea_esc0").loc["4000", "mod"], 2),
            "subidas_tranvia_h": round(val.set_index("linea_esc0").loc["4000", "subidas_h"]),
            "r_lineas": round(np.corrcoef(val["mod"], val["obs"])[0, 1], 3),
            "spearman_lineas": round(g["mod"].corr(g["obs"], method="spearman"), 3),
            "G-V1_dentro_25%": round(100 * ((g["mod"] - g.obs).abs() / g.obs < 0.25).mean(), 1),
            "min_puerta_a_puerta": r["indicadores"]["min_puerta_a_puerta"]}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    v10 = importlib.import_module("10_velocidad_bus_corredor")
    tv = importlib.import_module("20_tiempos_viaje")
    lin, par = gp.cargar_oferta()
    fac_actual = gp.factores_sumo(par)
    inter = intervalos_por_linea(par, velocidad_trafico())
    fac_a = factores_trafico(par, inter)
    print(f"líneas con reparto por tráfico: {len(inter)} de {par.id_ld.nunique()}", flush=True)
    fac_a_completo = {**fac_actual, **fac_a}          # las líneas sin recorrido en SUMO (tranvía) quedan como hoy

    # coherencia con Google en los 20 trayectos (como 10_velocidad_bus_corredor.py), con cada reparto
    net, nodos = tv._red_y_nodos()
    tt = tv.tiempos_simulados(v10.CORRIDA, net)
    g = tv.google()
    a_utm = pyproj.Transformer.from_crs(4326, 32717, always_xy=True)
    caminos = {}
    for i, od in enumerate(tv.TRAYECTOS, 1):
        ar = v10.camino_aristas(net, tt, nodos[od[0]], nodos[od[1]])
        if ar:
            ll = [net.convertXY2LonLat(x, y) for eid in ar for x, y in net.getEdge(eid).getShape()]
            xs, ys = a_utm.transform([p[0] for p in ll], [p[1] for p in ll])
            caminos[i] = (od, np.array(xs), np.array(ys), sum(net.getEdge(e).getLength() for e in ar) / 1000)
    filas_c = []
    for nombre, f in [("actual", fac_actual), ("opción A", fac_a_completo)]:
        tb = v10.tramos_bus(par, gp.construir_grafo(lin, par, f))
        for i, (od, xs, ys, km) in caminos.items():
            c = tb[(v10.dist_a_polilinea(tb.ax.values, tb.ay.values, xs, ys) < v10.CAMINO_M)
                   & (v10.dist_a_polilinea(tb.bx.values, tb.by.values, xs, ys) < v10.CAMINO_M)]
            if len(c):
                gm = g[g.n == i].google_medio.iloc[0]
                filas_c.append({"reparto": nombre, "n": i, "trayecto": od, "auto_google_kmh": round(60 * km / gm, 1),
                                "bus_grafo_kmh": round(60 * c.km.sum() / c["min"].sum(), 1), "km_bus": c.km.sum()})
    c1 = pd.DataFrame(filas_c)
    c1["bus_mas_rapido"] = c1.bus_grafo_kmh > c1.auto_google_kmh
    c1.to_csv(OUT / "11_coherencia_google.csv", index=False, encoding="utf-8-sig")

    # asignación con cada reparto
    cache = {"oferta": (lin, par), "od": gp.cargar_demanda(), "celdas": gp.armar_celdas()}
    gp.cargar_oferta = lambda: (cache["oferta"][0].copy(), cache["oferta"][1].copy())
    gp.cargar_demanda = lambda: cache["od"]
    gp.armar_celdas = lambda: cache["celdas"]
    filas = []
    for nombre, f in [("actual (reparto según el bus en SUMO)", fac_actual),
                      ("opción A (reparto según el tráfico en SUMO)", fac_a_completo)]:
        gp.factores_sumo = lambda p, f=f: f
        ev = ev_mod.Evaluador()
        r = ev.evaluar()
        ev.cerrar()
        filas.append({"variante": nombre, **validacion(ev, r, gp)})
        print(filas[-1], flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(OUT / "11_opcion_a.csv", index=False, encoding="utf-8-sig")

    resumen_c = c1.groupby("reparto").apply(lambda d: pd.Series({
        "trayectos": len(d), "bus_mas_rapido_que_auto": int(d.bus_mas_rapido.sum()),
        "bus_kmh": round(60 * d.km_bus.sum() / (d.km_bus / d.bus_grafo_kmh * 60).sum(), 1)}), include_groups=False)
    res = ["Opción A: reparto de la velocidad del bus según el tráfico (11_reparto_velocidad_autos.py)", "",
           f"Líneas con reparto por tráfico: {len(inter)}", "",
           "Coherencia con Google (auto según Google: 13.6 km/h en conjunto):", resumen_c.to_string(), "",
           "Asignación (observado: tranvía 5.4 %; criterio G-V1: >= 95 % de líneas dentro del 25 %):", t.to_string(index=False),
           "", "Prueba: el modelo no cambia hasta que Pedro lo decida."]
    (OUT / "11_resumen.txt").write_text("\n".join(res), encoding="utf-8")
    print("\n".join(res))
