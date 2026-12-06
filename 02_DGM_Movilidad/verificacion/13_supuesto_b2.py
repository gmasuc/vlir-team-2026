"""
Verificación 13: supuesto B2 de la velocidad del bus (aprobado por Pedro el 19-11-2026, registro G21).

Regla: en cada tramo, el bus no va más rápido que el tráfico de esa calle. El tráfico real se estima con la velocidad
del tráfico en SUMO (todos los vehículos, 7:00-8:00), llevada al nivel de Google Maps: en SUMO los autos tardan una
fracción del tiempo de Google, y esa fracción se calcula SOLO con los 10 trayectos impares. Los 10 pares quedan para
comprobar. No se suma la detención en las paradas, así que el límite favorece al bus (es conservador).
Se usa junto al supuesto actual: el método se corre con los dos.

Pasos:
1. Factor de Google con los trayectos impares.
2. Velocidad del tráfico (al nivel de Google) en cada tramo de bus del grafo -> optimizacion/grafo_pasajeros/
   velocidad_trafico_tramos.csv (lo lee 02_grafo_pasajeros.py con la opción bus_trafico).
3. Comparación de los dos supuestos: tranvía, reparto entre líneas, tiempo de cada línea frente al Escenario 0 y
   coherencia con Google (bus frente a auto) en los trayectos pares e impares.

Uso:    py verificacion/13_supuesto_b2.py
Salida: verificacion/resultados/13_supuestos.csv, 13_coherencia_google.csv, 13_tiempo_lineas.csv y 13_resumen.txt
Autor:  Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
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
sys.path.insert(0, str(AQUI))
OUT = AQUI / "resultados"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    v10 = importlib.import_module("10_velocidad_bus_corredor")
    v11 = importlib.import_module("11_reparto_velocidad_autos")
    tv = importlib.import_module("20_tiempos_viaje")

    # 1. factor de Google (solo trayectos impares)
    t = tv.tiempos_trayectos(v10.CORRIDA).merge(tv.google(), on="n")
    imp = t[t.n % 2 == 1]
    factor = imp.min_modelo.sum() / imp.google_medio.sum()          # tiempo SUMO / tiempo Google
    par_ = t[t.n % 2 == 0]
    print(f"factor (impares): {factor:.3f}; en los pares sería {par_.min_modelo.sum() / par_.google_medio.sum():.3f}",
          flush=True)

    # 2. velocidad del tráfico al nivel de Google en cada tramo de bus del grafo
    lin, par = gp.cargar_oferta()
    inter = v11.intervalos_por_linea(par, v11.velocidad_trafico())
    filas = []
    for k, g in par.sort_values(["id_ld", "k"]).groupby("id_ld"):
        if k not in inter:
            continue
        iv = inter[k]
        p, m = list(g.parada), list(g.pos_m)
        for a, b, ma, mb in zip(p, p[1:], m, m[1:]):
            mid = (ma + mb) / 2
            dentro = [v for pa, pb, v in iv if pa <= mid <= pb]
            v = dentro[0] if dentro else min(iv, key=lambda q: min(abs(q[0] - mid), abs(q[1] - mid)))[2]
            filas.append({"id_ld": k, "a": a, "b": b, "kmh_trafico_sumo": round(v, 2),
                          "kmh_trafico_google": round(v * factor, 2)})
    vt = pd.DataFrame(filas)
    vt.to_csv(gp.TRAFICO_CSV, index=False, encoding="utf-8-sig")
    print(f"tramos con velocidad del tráfico: {len(vt)} en {vt.id_ld.nunique()} recorridos; "
          f"mediana {vt.kmh_trafico_google.median():.1f} km/h al nivel de Google", flush=True)

    # 3. comparación de los dos supuestos
    fac = gp.factores_sumo(par)
    net, nodos = tv._red_y_nodos()
    tt = tv.tiempos_simulados(v10.CORRIDA, net)
    goo = tv.google()
    a_utm = pyproj.Transformer.from_crs(4326, 32717, always_xy=True)
    caminos = {}
    for i, od in enumerate(tv.TRAYECTOS, 1):
        ar = v10.camino_aristas(net, tt, nodos[od[0]], nodos[od[1]])
        if ar:
            ll = [net.convertXY2LonLat(x, y) for eid in ar for x, y in net.getEdge(eid).getShape()]
            xs, ys = a_utm.transform([q[0] for q in ll], [q[1] for q in ll])
            caminos[i] = (np.array(xs), np.array(ys), sum(net.getEdge(e).getLength() for e in ar) / 1000)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")

    cache = {"oferta": (lin, par), "fac": fac, "od": gp.cargar_demanda(), "celdas": gp.armar_celdas()}
    gp.cargar_oferta = lambda: (cache["oferta"][0].copy(), cache["oferta"][1].copy())
    gp.factores_sumo = lambda p: cache["fac"]
    gp.cargar_demanda = lambda: cache["od"]
    gp.armar_celdas = lambda: cache["celdas"]

    sup, coh, tl = [], [], []
    for nombre, b2 in [("actual", False), ("B2: el bus no supera al tráfico", True)]:
        gp.BUS_TRAFICO = b2
        gp._TRAFICO.clear()
        G = gp.construir_grafo(lin, par, fac)
        tb = v10.tramos_bus(par, G)
        for i, (xs, ys, km) in caminos.items():
            c = tb[(v10.dist_a_polilinea(tb.ax.values, tb.ay.values, xs, ys) < v10.CAMINO_M)
                   & (v10.dist_a_polilinea(tb.bx.values, tb.by.values, xs, ys) < v10.CAMINO_M)]
            if len(c):
                gm = goo[goo.n == i].google_medio.iloc[0]
                coh.append({"supuesto": nombre, "n": i, "grupo": "impar" if i % 2 else "par",
                            "auto_google_kmh": 60 * km / gm, "bus_kmh": 60 * c.km.sum() / c["min"].sum(), "km_bus": c.km.sum()})
        # tiempo de cada línea del grafo frente al observado
        tlin = tb.groupby("id_ld").agg(km=("km", "sum"), min=("min", "sum"))
        tlin["linea_esc0"] = tlin.index.map(lin.set_index("id_ld").linea_esc0)
        tlin["kmh_obs"] = tlin.linea_esc0.map(e0.vo_pico)
        tlin["tiempo_grafo/obs"] = (tlin["min"] / tlin.km) / (60 / tlin.kmh_obs)
        tl.append(tlin.assign(supuesto=nombre))
        ev = ev_mod.Evaluador()
        r = ev.evaluar()
        ev.cerrar()
        sup.append({"supuesto": nombre, **v11.validacion(ev, r, gp),
                    "tiempo_linea_vs_obs_mediana": round(tlin["tiempo_grafo/obs"].median(), 2)})
        print(sup[-1], flush=True)
    gp.BUS_TRAFICO = False
    s = pd.DataFrame(sup)
    s.to_csv(OUT / "13_supuestos.csv", index=False, encoding="utf-8-sig")
    c = pd.DataFrame(coh)
    c["bus_mas_rapido"] = c.bus_kmh > c.auto_google_kmh
    c.to_csv(OUT / "13_coherencia_google.csv", index=False, encoding="utf-8-sig")
    pd.concat(tl).to_csv(OUT / "13_tiempo_lineas.csv", encoding="utf-8-sig")
    rc = c.groupby(["supuesto", "grupo"]).apply(lambda d: pd.Series({
        "trayectos": len(d), "bus_mas_rapido_que_auto": int(d.bus_mas_rapido.sum()),
        "bus_kmh": round(60 * d.km_bus.sum() / (d.km_bus / d.bus_kmh * 60).sum(), 1),
        "auto_google_kmh": round(d.auto_google_kmh.median(), 1)}), include_groups=False)
    res = ["Supuesto B2: el bus no va más rápido que el tráfico (13_supuesto_b2.py)", "",
           f"Factor de Google (tiempo SUMO / tiempo Google, trayectos impares): {factor:.3f}",
           f"Tramos con velocidad del tráfico: {len(vt)} en {vt.id_ld.nunique()} recorridos", "",
           "Coherencia con Google (los pares no se usaron para el factor):", rc.to_string(), "",
           "Asignación. Referencias del tranvía: 5.4 % (Escenario 0, demanda diaria = validaciones) y "
           "18.2 % de 7:00 a 8:00 / 13.8 % al día (datosmov, viajes por modo). El grafo mide subidas.",
           s.to_string(index=False), "",
           "tiempo_linea_vs_obs_mediana: tiempo de la línea en el grafo / tiempo observado del Escenario 0 (1 = igual)."]
    (OUT / "13_resumen.txt").write_text("\n".join(res), encoding="utf-8")
    print("\n".join(res))
