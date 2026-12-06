"""
¿Cuántos viajes de transporte público asigna el grafo como viajes «a pie» y qué pasa con el tranvía si se obligan a
subir? (registro G33, 02-12-2026)

La demanda del grafo son viajes que se hicieron en bus o tranvía (datosmov 2025, G12). Sin embargo, el grafo permite
llegar caminando de la celda de origen a la de destino (acceso a una parada y salida desde esa misma parada, o caminata
entre paradas cercanas). Esos viajes no suben a ningún vehículo y se pierden para el bus y el tranvía.

Con caminos mínimos y los pesos del evaluador (línea base G24 + G27 + G32) se mide:
  1. la parte de la demanda cuyo mejor camino no sube a ningún vehículo (total y en el mercado directo del tranvía);
  2. para esos viajes, el mejor camino obligado a subir al menos una vez (grafo en dos capas: antes y después de
     subir) y si usa el tranvía;
  3. una estimación de la parte del tranvía si esos viajes se asignaran al transporte público.
Es una aproximación (caminos mínimos, no estrategias óptimas): indica el orden de magnitud.
Uso (desde 02_DGM_Movilidad): py verificacion/20_viajes_a_pie.py
Salidas: verificacion/resultados/20_viajes_a_pie.csv y 20_viajes_a_pie_distancia.csv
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
CAMINAR = ("acceso", "salida", "caminar")


def main():
    evm._sin_ahorro_de_energia()
    ev = evm.Evaluador(procesos=1, bus_kmh=17.8)
    r = ev.evaluar()
    ev.cerrar()
    t = r["totales"]
    pc, pe = ev.pesos["caminar"], ev.pesos["espera"]
    G = ev.G

    def costo(e):
        if e["tipo"] in CAMINAR:
            return pc * e["w"]
        if e["tipo"] == "subir":
            return pe * e.get("espera", 0.0) + gp.PEN_SUBIDA
        return e["w"]

    # grafo en dos capas: 0 = todavía no subió, 1 = ya subió
    H = nx.DiGraph()
    for a, b, e in G.edges(data=True):
        c = costo(e)
        lk = e.get("id_ld")
        tram = bool(lk) and lk.startswith("RUTA TRANVIA") and e["tipo"] == "viajar"
        if e["tipo"] == "subir":
            H.add_edge((a, 0), (b, 1), c=c, tram=False, sube=True)
            H.add_edge((a, 1), (b, 1), c=c, tram=False, sube=True)
        else:
            H.add_edge((a, 0), (b, 0), c=c, tram=tram, sube=False)
            H.add_edge((a, 1), (b, 1), c=c, tram=tram, sube=False)

    odc = ev.odc
    celdas = odc.index.values
    m = odc.values.copy()
    np.fill_diagonal(m, 0)
    total = m.sum()

    # mercado directo del tranvía (igual que 15_diagnostico_tranvia.py)
    _, cel = gp.armar_celdas()
    trp = ev.par[ev.par.id_ld.str.startswith("RUTA TRANVIA")].drop_duplicates("parada")
    pts = np.array([[g.representative_point().x, g.representative_point().y] for g in cel.loc[odc.index].geometry])
    d = np.hypot(pts[:, None, 0] - trp.x.values[None, :], pts[:, None, 1] - trp.y.values[None, :])
    cerca = d.min(axis=1) < 600
    pmas = d.argmin(axis=1)

    zona = cel.loc[odc.index].zona_od.values
    filas = []
    a_pie = a_pie_directo = directo = 0.0
    obligados_tram = obligados_subidas = 0.0
    for i, o in enumerate(celdas):
        src0 = (("O", o), 0)
        if src0 not in H:
            continue
        dist, paths = nx.single_source_dijkstra(H, src0, weight="c")
        for j, dst in enumerate(celdas):
            q = m[i, j]
            if q <= 0:
                continue
            en_directo = cerca[i] and cerca[j] and pmas[i] != pmas[j]
            directo += q if en_directo else 0
            d0, d1 = dist.get((("D", dst), 0), np.inf), dist.get((("D", dst), 1), np.inf)
            pie = d0 <= d1
            filas.append((q, pie, zona[i] == zona[j], float(np.hypot(*(pts[i] - pts[j])))))
            if pie:                          # el mejor camino no sube a ningún vehículo
                a_pie += q
                a_pie_directo += q if en_directo else 0
                p = paths.get((("D", dst), 1))
                if p is None:
                    continue
                usa_tram = any(H[x][y]["tram"] for x, y in zip(p[:-1], p[1:]))
                n_sub = sum(H[x][y]["sube"] for x, y in zip(p[:-1], p[1:]))
                obligados_subidas += q * n_sub
                obligados_tram += q if usa_tram else 0
    est = 100 * (t["subidas_tranvia"] + obligados_tram) / (t["subidas"] + obligados_subidas)
    res = {"viajes_h": total, "viajes_a_pie_h": a_pie, "viajes_a_pie_%": 100 * a_pie / total,
           "mercado_directo_h": directo, "a_pie_en_mercado_directo_%": 100 * a_pie_directo / directo,
           "obligados_a_subir_usan_tranvia_h": obligados_tram, "obligados_subidas_h": obligados_subidas,
           "tranvia_%_linea_base": 100 * t["subidas_tranvia"] / t["subidas"],
           "tranvia_%_si_suben_estimado": est,
           "subidas_por_viaje_evaluador": t["subidas"] / t["viajes"]}
    f = pd.DataFrame(filas, columns=["q", "pie", "misma_zona", "dist_m"])
    res["viajes_misma_zona_%"] = 100 * f.q[f.misma_zona].sum() / f.q.sum()
    res["a_pie_que_son_de_la_misma_zona_%"] = 100 * f.q[f.pie & f.misma_zona].sum() / f.q[f.pie].sum()
    res["misma_zona_que_van_a_pie_%"] = 100 * f.q[f.pie & f.misma_zona].sum() / f.q[f.misma_zona].sum()
    res["otra_zona_que_van_a_pie_%"] = 100 * f.q[f.pie & ~f.misma_zona].sum() / f.q[~f.misma_zona].sum()
    f["rango"] = pd.cut(f.dist_m, [0, 500, 1000, 1500, 2000, 3000, 1e6],
                        labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">3 km"])
    g = f.groupby("rango", observed=True).apply(lambda x: pd.Series({
        "viajes_h": x.q.sum(), "a_pie_%": 100 * x.q[x.pie].sum() / x.q.sum(),
        "misma_zona_%": 100 * x.q[x.misma_zona].sum() / x.q.sum()}), include_groups=False)
    g.round(1).to_csv(OUT / "20_viajes_a_pie_distancia.csv", encoding="utf-8-sig")
    print(g.round(1).to_string())
    od = gp.cargar_demanda()
    res["datosmov_intrazonal_%"] = 100 * np.trace(od.values) / od.values.sum()
    s = pd.Series(res)
    s.to_csv(OUT / "20_viajes_a_pie.csv", header=["valor"], encoding="utf-8-sig")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
