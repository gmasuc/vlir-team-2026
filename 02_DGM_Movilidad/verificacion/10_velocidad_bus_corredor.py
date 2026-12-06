"""
Verificación 10: ¿la velocidad del bus en el grafo es creíble? (pruebas aprobadas por Pedro el 19-11-2026)

1. Coherencia: en cada uno de los 20 trayectos de Google Maps (salida 7:30), la velocidad del auto según Google frente a
   la del bus del grafo en las mismas calles (tramos de bus con sus dos paradas a < 60 m del camino del auto).
   Un bus en tráfico mixto, con paradas, no debería ir más rápido que un auto en la misma calle.
2. Sensibilidad (prueba, no cambio del modelo): en los tramos de bus del corredor del tranvía (dos paradas a < 150 m de
   su recorrido) se limita la velocidad del bus
   - a la velocidad del auto según Google (total de km / total de minutos de los 20 trayectos), o
   - a la velocidad del mismo tramo en el simulador (SUMO, sin escalar al Escenario 0),
   y se mide cuánto cambia la parte del tranvía.

Uso:    py verificacion/10_velocidad_bus_corredor.py
Salida: verificacion/resultados/10_coherencia_google.csv, 10_sensibilidad_corredor.csv y 10_resumen.txt
Autor:  Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import heapq
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
sys.path.insert(0, str(BASE / "optimizacion"))
sys.path.insert(0, str(BASE / "simulacion_sumo"))
OUT = AQUI / "resultados"
CORRIDA = "calibrada_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc"
CAMINO_M, CORREDOR_M = 60, 150


def dist_a_polilinea(px, py, xs, ys):
    d = np.full(len(px), np.inf)
    for i in range(len(xs) - 1):
        ax, ay, bx, by = xs[i], ys[i], xs[i + 1], ys[i + 1]
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / max(vx * vx + vy * vy, 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(px - ax - t * vx, py - ay - t * vy))
    return d


def camino_aristas(net, tt, origen, destino):
    """como 20_tiempos_viaje.camino_mas_rapido, pero devuelve la lista de tramos de calle del camino."""
    destinos = {e.getID() for e in destino.getIncoming() if e.allows("passenger")}
    cola, previo, visto = [], {}, set()
    for e in origen.getOutgoing():
        if e.allows("passenger"):
            heapq.heappush(cola, (tt.get(e.getID(), e.getLength() / e.getSpeed()), e.getID(), None))
    while cola:
        c, eid, ant = heapq.heappop(cola)
        if eid in visto:
            continue
        visto.add(eid)
        previo[eid] = ant
        if eid in destinos:
            out = []
            while eid is not None:
                out.append(eid)
                eid = previo[eid]
            return out[::-1]
        for sig in net.getEdge(eid).getOutgoing():
            if sig.allows("passenger") and sig.getID() not in visto:
                heapq.heappush(cola, (c + tt.get(sig.getID(), sig.getLength() / sig.getSpeed()), sig.getID(), eid))
    return []


def tramos_bus(par, G):
    """tramos de bus del grafo (paradas seguidas) con su velocidad en km/h."""
    filas = []
    for k, g in par[~par.id_ld.str.startswith("RUTA TRANVIA")].groupby("id_ld"):
        g = list(g.sort_values("k").itertuples())
        for r, s in zip(g, g[1:]):
            e = G.edges[("R", k, r.k), ("R", k, s.k)]
            filas.append({"id_ld": k, "a": r.parada, "b": s.parada, "ax": r.x, "ay": r.y, "bx": s.x, "by": s.y,
                          "km": (s.pos_m - r.pos_m) / 1000, "min": e["min_real"]})
    t = pd.DataFrame(filas)
    t["kmh"] = 60 * t.km / t["min"]
    return t


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    tv = importlib.import_module("20_tiempos_viaje")
    lin, par = gp.cargar_oferta()
    fac = gp.factores_sumo(par)
    G = gp.construir_grafo(lin, par, fac)
    tb = tramos_bus(par, G)

    # 1. coherencia con Google, trayecto por trayecto
    net, nodos = tv._red_y_nodos()
    tt = tv.tiempos_simulados(CORRIDA, net)
    g = tv.google()
    a_utm = pyproj.Transformer.from_crs(4326, 32717, always_xy=True)
    filas = []
    for i, od in enumerate(tv.TRAYECTOS, 1):
        ar = camino_aristas(net, tt, nodos[od[0]], nodos[od[1]])
        if not ar:
            continue
        pts = [p for eid in ar for p in net.getEdge(eid).getShape()]
        lonlat = [net.convertXY2LonLat(x, y) for x, y in pts]
        xs, ys = a_utm.transform([p[0] for p in lonlat], [p[1] for p in lonlat])
        km = sum(net.getEdge(eid).getLength() for eid in ar) / 1000
        cerca = tb[(dist_a_polilinea(tb.ax.values, tb.ay.values, np.array(xs), np.array(ys)) < CAMINO_M)
                   & (dist_a_polilinea(tb.bx.values, tb.by.values, np.array(xs), np.array(ys)) < CAMINO_M)]
        gg = g[g.n == i].iloc[0]
        filas.append({"n": i, "trayecto": od, "km_camino": round(km, 2), "google_min": gg.google_medio,
                      "auto_google_kmh": round(60 * km / gg.google_medio, 1), "tramos_bus": len(cerca),
                      "km_bus": round(cerca.km.sum(), 2),
                      "bus_grafo_kmh": round(60 * cerca.km.sum() / cerca["min"].sum(), 1) if len(cerca) else np.nan})
    c1 = pd.DataFrame(filas)
    c1["bus_mas_rapido"] = c1.bus_grafo_kmh > c1.auto_google_kmh
    c1.to_csv(OUT / "10_coherencia_google.csv", index=False, encoding="utf-8-sig")
    auto_kmh = 60 * c1.km_camino.sum() / c1.google_min.sum()

    # 2. sensibilidad: limitar la velocidad del bus en el corredor del tranvía
    tr = par[par.id_ld == "RUTA TRANVIA|Ida"].sort_values("pos_m")
    da = dist_a_polilinea(tb.ax.values, tb.ay.values, tr.x.values, tr.y.values)
    db = dist_a_polilinea(tb.bx.values, tb.by.values, tr.x.values, tr.y.values)
    corr = tb[(da < CORREDOR_M) & (db < CORREDOR_M)]
    v_sumo = gp.velocidades_sumo(par) * 60 / 1000              # km/h en SUMO, por tramo
    med_sumo = v_sumo.groupby(level=0).median()
    kmh_linea = lin.set_index("id_ld").kmh

    def factores_limitados(tope):
        f = dict(fac)
        for r in corr.itertuples():
            clave = (r.id_ld, r.a, r.b)
            limite = tope(r)
            if np.isfinite(limite) and limite > 0:
                f[clave] = min(f.get(clave, 1.0), limite / kmh_linea[r.id_ld])
        return f

    variantes = [("actual", fac),
                 (f"bus del corredor ≤ auto según Google ({auto_kmh:.1f} km/h)", factores_limitados(lambda r: auto_kmh)),
                 ("bus del corredor ≤ su velocidad en SUMO",
                  factores_limitados(lambda r: v_sumo.get((r.id_ld, r.a, r.b), med_sumo.get(r.id_ld, np.nan))))]
    cache = {"oferta": (lin, par), "od": gp.cargar_demanda(), "celdas": gp.armar_celdas()}
    gp.cargar_oferta = lambda: (cache["oferta"][0].copy(), cache["oferta"][1].copy())
    gp.cargar_demanda = lambda: cache["od"]
    gp.armar_celdas = lambda: cache["celdas"]
    filas = []
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    for nombre, f in variantes:
        gp.factores_sumo = lambda p, f=f: f
        ev = ev_mod.Evaluador()
        r = ev.evaluar()
        ev.cerrar()
        L = ev.lin.copy()
        L["subidas_h"] = L.id_ld.map(r["subidas"]).fillna(0)
        val = L.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
        val["dem"] = val.linea_esc0.map(e0.demanda_dia)
        val = val.dropna(subset=["dem"])
        val["mod"] = 100 * val.subidas_h / val.subidas_h.sum()
        val["obs"] = 100 * val.dem / val.dem.sum()
        filas.append({"variante": nombre, "tranvia_%": round(val.set_index("linea_esc0").loc["4000", "mod"], 2),
                      "subidas_tranvia_h": round(val.set_index("linea_esc0").loc["4000", "subidas_h"]),
                      "r_lineas": round(np.corrcoef(val["mod"], val["obs"])[0, 1], 3),
                      "min_puerta_a_puerta": r["indicadores"]["min_puerta_a_puerta"]})
        print(filas[-1], flush=True)
    c2 = pd.DataFrame(filas)
    c2.to_csv(OUT / "10_sensibilidad_corredor.csv", index=False, encoding="utf-8-sig")

    con = c1.dropna(subset=["bus_grafo_kmh"])
    res = [
        "¿Es creíble la velocidad del bus en el grafo? (10_velocidad_bus_corredor.py)",
        "",
        f"1. Trayectos de Google con tramos de bus en las mismas calles: {len(con)} de {len(c1)}",
        f"   auto según Google: {auto_kmh:.1f} km/h en conjunto; bus del grafo en esas calles: "
        f"{60 * con.km_bus.sum() / (con.km_bus / con.bus_grafo_kmh * 60).sum():.1f} km/h",
        f"   trayectos donde el bus del grafo va más rápido que el auto según Google: {int(con.bus_mas_rapido.sum())} de {len(con)}",
        con[["n", "trayecto", "auto_google_kmh", "bus_grafo_kmh", "km_bus", "bus_mas_rapido"]].to_string(index=False),
        "",
        f"2. Tramos de bus en el corredor del tranvía: {len(corr)} ({corr.km.sum():.0f} km); hoy a {60 * corr.km.sum() / corr['min'].sum():.1f} km/h",
        c2.to_string(index=False),
        "   (observado: tranvía 5.4 % de la demanda diaria; prueba, no cambio del modelo)",
    ]
    (OUT / "10_resumen.txt").write_text("\n".join(res), encoding="utf-8")
    print("\n".join(res))
