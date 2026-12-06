"""
¿Por qué el tranvía pierde frente al bus en los viajes que podría servir? (registro G33, 02-12-2026)

Línea base vigente (G24 + G27 + G32). Para los viajes del «mercado directo» del tranvía (origen y destino a < 600 m
de una parada del tranvía, en celdas distintas y con paradas más cercanas distintas; ver 15_diagnostico_tranvia.py)
se compara, con caminos mínimos sobre el mismo grafo y los mismos pesos del evaluador:
  - el mejor camino que usa el tranvía (sin buses);
  - el mejor camino solo en bus (sin tranvía).
Costo = caminata × 1.5 + espera × 1.5 + 5 min por subida + minutos a bordo (tranvía × 0.6). Se informa qué parte del
viaje explica la diferencia (caminata, espera, subidas, a bordo) y la caminata de acceso a las paradas del tranvía.
Es una aproximación con caminos mínimos (el evaluador usa estrategias óptimas, que reparten entre varias líneas):
sirve para ver los componentes, no para recalcular la parte del tranvía.
Uso (desde 02_DGM_Movilidad): py verificacion/19_acceso_tranvia.py
Salidas: verificacion/resultados/19_acceso_tranvia.csv (resumen) y 19_acceso_tranvia_pares.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"
RADIO = 600
CAMINAR = ("acceso", "salida", "caminar")


def main():
    evm._sin_ahorro_de_energia()
    ev = evm.Evaluador(procesos=1, bus_kmh=17.8)
    ev.cerrar()
    pc, pe = ev.pesos["caminar"], ev.pesos["espera"]
    G = ev.G

    def costo(a, b, e):
        t = e["tipo"]
        if t in CAMINAR:
            return pc * e["w"]
        if t == "subir":
            return pe * e.get("espera", 0.0) + gp.PEN_SUBIDA
        return e["w"]

    for a, b, e in G.edges(data=True):
        e["c"] = costo(a, b, e)
        lk = e.get("id_ld")
        e["modo"] = None if lk is None else ("tranvia" if lk.startswith("RUTA TRANVIA") else "bus")

    def sin(modo):                        # vista del grafo sin las aristas de subir/viajar de un modo
        return nx.subgraph_view(G, filter_edge=lambda a, b: G[a][b].get("modo") != modo)

    solo_tranvia, solo_bus = sin("bus"), sin("tranvia")

    # mercado directo
    _, cel = gp.armar_celdas()
    odc = ev.odc
    tr = ev.par[ev.par.id_ld.str.startswith("RUTA TRANVIA")].drop_duplicates("parada")
    pts = np.array([[g.representative_point().x, g.representative_point().y] for g in cel.loc[odc.index].geometry])
    d = np.hypot(pts[:, None, 0] - tr.x.values[None, :], pts[:, None, 1] - tr.y.values[None, :])
    dmin, pmas = d.min(axis=1), d.argmin(axis=1)
    cerca = np.where(dmin < RADIO)[0]
    celdas = odc.index.values

    def desglose(H, o, dest):
        try:
            camino = nx.dijkstra_path(H, ("O", o), ("D", dest), weight="c")
        except nx.NetworkXNoPath:
            return None
        r = {"costo": 0.0, "caminar_min": 0.0, "espera_min": 0.0, "subidas": 0, "bordo_min": 0.0, "acceso_m": 0.0}
        for a, b in zip(camino[:-1], camino[1:]):
            e = H[a][b]
            r["costo"] += e["c"]
            if e["tipo"] in CAMINAR:
                r["caminar_min"] += e["w"]
                if e["tipo"] in ("acceso", "salida"):
                    r["acceso_m"] += e["w"] * gp.CAMINAR_M_MIN / gp.RODEO     # en línea recta
            elif e["tipo"] == "subir":
                r["espera_min"] += e.get("espera", 0.0)
                r["subidas"] += 1
            elif e["tipo"] == "viajar":
                r["bordo_min"] += e.get("min_real", e["w"])
        return r

    filas = []
    for i in cerca:
        for j in cerca:
            if i == j or pmas[i] == pmas[j] or odc.values[i, j] <= 0:
                continue
            t = desglose(solo_tranvia, celdas[i], celdas[j])
            b = desglose(solo_bus, celdas[i], celdas[j])
            if t is None or b is None or t["subidas"] == 0:
                continue
            f = {"origen": celdas[i], "destino": celdas[j], "viajes_h": odc.values[i, j]}
            f.update({f"tr_{k}": v for k, v in t.items()})
            f.update({f"bus_{k}": v for k, v in b.items()})
            filas.append(f)
    p = pd.DataFrame(filas)
    p["gana_tranvia"] = p.tr_costo < p.bus_costo
    p.to_csv(OUT / "19_acceso_tranvia_pares.csv", index=False, encoding="utf-8-sig")

    w = p.viajes_h
    def m(c):
        return (p[c] * w).sum() / w.sum()
    res = {"pares": len(p), "viajes_h": w.sum(), "viajes_donde_gana_tranvia_%": 100 * w[p.gana_tranvia].sum() / w.sum()}
    for k in ("costo", "caminar_min", "espera_min", "subidas", "bordo_min", "acceso_m"):
        res[f"tranvia_{k}"] = m(f"tr_{k}")
        res[f"bus_{k}"] = m(f"bus_{k}")
    # aporte de cada componente a la diferencia de costo (tranvía - bus), en minutos generalizados
    res["dif_costo"] = res["tranvia_costo"] - res["bus_costo"]
    res["dif_por_caminar"] = pc * (res["tranvia_caminar_min"] - res["bus_caminar_min"])
    res["dif_por_espera"] = pe * (res["tranvia_espera_min"] - res["bus_espera_min"])
    res["dif_por_subidas"] = gp.PEN_SUBIDA * (res["tranvia_subidas"] - res["bus_subidas"])
    res["dif_por_bordo"] = res["dif_costo"] - res["dif_por_caminar"] - res["dif_por_espera"] - res["dif_por_subidas"]
    li = ev.lin.set_index("id_ld")
    tram = li[li.modo == "tranvia"]
    res["tranvia_intervalo_min"] = float(tram.intervalo_min.iloc[0])
    res["tranvia_kmh"] = float(tram.kmh.iloc[0])
    res["tranvia_cv"] = float(tram.cv_intervalo.iloc[0])
    s = pd.Series(res)
    s.to_csv(OUT / "19_acceso_tranvia.csv", header=["valor"], encoding="utf-8-sig")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
