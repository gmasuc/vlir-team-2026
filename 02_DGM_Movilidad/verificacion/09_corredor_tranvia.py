"""
Verificación 9: el tranvía frente a los buses de su corredor (pasos a y b, aprobados por Pedro el 19-11-2026).

a. Tramos de bus del grafo que van por el corredor del tranvía (las dos paradas a < 150 m de su recorrido):
   la velocidad del bus en esos tramos, cuántos buses pasan por hora y cuántas líneas los comparten, frente a la
   velocidad (Escenario 0) y la frecuencia del tranvía.
b. Viajes de ejemplo entre celdas junto a dos paradas del tranvía: el mejor camino con tranvía y el mejor solo en bus,
   paso por paso (caminar, esperar, viajar, transbordar). Es el camino más corto en costo generalizado, con la espera
   de una sola línea; la asignación real reparte entre varias líneas.

Uso:    py verificacion/09_corredor_tranvia.py
Salida: verificacion/resultados/09_tramos_corredor.csv, 09_viajes_ejemplo.csv y 09_resumen.txt
Autor:  Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
OUT = AQUI / "resultados"
CORREDOR_M = 150
# viajes de ejemplo: (parada de origen, parada de destino) del tranvía
EJEMPLOS = [("T6", "T14n"), ("T1", "T17"), ("T7", "T20"), ("T15n", "T3")]


def dist_a_polilinea(px, py, xs, ys):
    """distancia de cada punto a la polilínea (xs, ys)."""
    d = np.full(len(px), np.inf)
    for i in range(len(xs) - 1):
        ax, ay, bx, by = xs[i], ys[i], xs[i + 1], ys[i + 1]
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / max(vx * vx + vy * vy, 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(px - ax - t * vx, py - ay - t * vy))
    return d


def pasos(G, camino):
    """reparte un camino del grafo en minutos por tipo de paso y líneas usadas."""
    r = {"caminar_acceso": 0.0, "esperar": 0.0, "penalizacion": 0.0, "a_bordo": 0.0, "caminar_transbordo": 0.0,
         "costo_generalizado": 0.0, "lineas": []}
    for u, v in zip(camino[:-1], camino[1:]):
        e = G.edges[u, v]
        r["costo_generalizado"] += e["w"]
        t = e["tipo"]
        if t in ("acceso", "salida"):
            r["caminar_acceso"] += e["w"]
        elif t == "subir":
            r["esperar"] += e["espera"]
            r["penalizacion"] += e["w"] - e["espera"]
            r["lineas"].append(e["id_ld"])
        elif t == "viajar":
            r["a_bordo"] += e["min_real"]
        elif t == "caminar":
            r["caminar_transbordo"] += e["w"]
    r["lineas"] = " → ".join(r["lineas"])
    return r


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gp = importlib.import_module("evaluador").gp
    lin, par = gp.cargar_oferta()
    fac = gp.factores_sumo(par)
    G = gp.construir_grafo(lin, par, fac)
    zon, cel = gp.armar_celdas()
    gp.conectar_celdas(G, par, cel)
    li = lin.set_index("id_ld")

    # a. tramos de bus en el corredor del tranvía
    tr = par[par.id_ld == "RUTA TRANVIA|Ida"].sort_values("pos_m")
    xs, ys = tr.x.values, tr.y.values
    par = par.assign(d_tranvia=dist_a_polilinea(par.x.values, par.y.values, xs, ys))
    filas = []
    for k, g in par[~par.id_ld.str.startswith("RUTA TRANVIA")].groupby("id_ld"):
        g = g.sort_values("k")
        for r, s in zip(g.itertuples(), list(g.itertuples())[1:]):
            if max(r.d_tranvia, s.d_tranvia) >= CORREDOR_M:
                continue
            e = G.edges[("R", k, r.k), ("R", k, s.k)]
            filas.append({"id_ld": k, "desde": r.nombre, "hasta": s.nombre, "km": (s.pos_m - r.pos_m) / 1000,
                          "min": e["min_real"], "buses_h": 60 / li.loc[k, "intervalo_min"],
                          "x": (r.x + s.x) / 2, "y": (r.y + s.y) / 2})
    t = pd.DataFrame(filas)
    t["kmh"] = 60 * t.km / t["min"]
    t.to_csv(OUT / "09_tramos_corredor.csv", index=False, encoding="utf-8-sig")
    # buses por hora y líneas en cada punto del corredor (tramos que pasan a < 150 m de cada parada del tranvía)
    por_parada = []
    for p in tr.itertuples():
        cerca = t[np.hypot(t.x - p.x, t.y - p.y) < 300]
        por_parada.append({"parada_tranvia": p.nombre, "lineas_bus": cerca.id_ld.str.split("|").str[0].nunique(),
                           "buses_h": cerca.drop_duplicates("id_ld").buses_h.sum(),
                           "kmh_bus": 60 * cerca.km.sum() / cerca["min"].sum() if len(cerca) else np.nan})
    pp = pd.DataFrame(por_parada)
    tram_kmh = li.loc["RUTA TRANVIA|Ida", "kmh"]
    tram_int = li.loc["RUTA TRANVIA|Ida", "intervalo_min"]

    # b. viajes de ejemplo
    sin_tram = G.copy()
    sin_tram.remove_edges_from([(u, v) for u, v, e in G.edges(data=True)
                                if e["tipo"] == "subir" and str(e.get("id_ld")).startswith("RUTA TRANVIA")])
    nombre = dict(zip(tr.parada, tr.nombre))

    def celda_junto(parada, tipo):
        """celda con la caminata más corta a esa parada del tranvía."""
        if tipo == "O":
            c = [(e["w"], u) for u, v, e in G.in_edges(("S", parada), data=True) if e["tipo"] == "acceso"]
        else:
            c = [(e["w"], v) for u, v, e in G.out_edges(("S", parada), data=True) if e["tipo"] == "salida"]
        return min(c)[1]

    ej = []
    for a, b in EJEMPLOS:
        o, d = celda_junto(a, "O"), celda_junto(b, "D")
        for red, nom in [(G, "con tranvía"), (sin_tram, "solo bus")]:
            camino = nx.dijkstra_path(red, o, d, weight="w")
            ej.append({"viaje": f"{nombre[a]} → {nombre[b]}", "opcion": nom, **pasos(G, camino)})
    e = pd.DataFrame(ej)
    num = ["caminar_acceso", "esperar", "penalizacion", "a_bordo", "caminar_transbordo", "costo_generalizado"]
    e[num] = e[num].round(1)
    e.to_csv(OUT / "09_viajes_ejemplo.csv", index=False, encoding="utf-8-sig")

    res = [
        "Tranvía frente a los buses de su corredor (09_corredor_tranvia.py)",
        "",
        f"Tranvía: {tram_kmh:.1f} km/h (Escenario 0), cada {tram_int:.0f} min ({60 / tram_int:.0f} por hora)",
        f"a. Tramos de bus a < {CORREDOR_M} m del tranvía: {len(t)} tramos de {t.id_ld.nunique()} recorridos, {t.km.sum():.1f} km",
        f"   velocidad del bus en esos tramos: {60 * t.km.sum() / t['min'].sum():.1f} km/h (total de km / total de minutos); "
        f"mediana por tramo {t.kmh.median():.1f} km/h",
        f"   tramos donde el bus va más rápido que el tranvía: {100 * (t.kmh > tram_kmh).mean():.0f} %",
        "",
        "   Junto a cada parada del tranvía (tramos de bus a < 300 m):",
        pp.round(1).to_string(index=False),
        "",
        "b. Viajes de ejemplo (minutos; costo generalizado = lo que el modelo minimiza, con el tranvía a 0.6):",
        e.to_string(index=False),
    ]
    (OUT / "09_resumen.txt").write_text("\n".join(res), encoding="utf-8")
    print("\n".join(res))
