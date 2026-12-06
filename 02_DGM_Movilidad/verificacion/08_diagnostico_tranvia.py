"""
Verificación 8: diagnóstico del tranvía (aprobado por Pedro el 17-11-2026).

El grafo da al tranvía el 2.2 % de las subidas en la hora pico, frente al 5.4 % de la demanda diaria del Escenario 0.
Los pesos ya se descartaron como causa (07_sensibilidad_pesos.py). Este diagnóstico mira tres cosas más:

A. Sensibilidad del transbordo (pruebas, no cambios del modelo):
   - base: caminar entre paradas a < 300 m, penalización de 5 min por subida;
   - radio de transbordo de 400 m;
   - penalización de 3 min por subida;
   - las dos juntas.
B. Demanda «natural» del tranvía: viajes cuyo origen y destino llegan a pie (< 600 m) a alguna parada del tranvía.
C. Para esos viajes, el mejor camino con tranvía frente al mejor camino solo en bus. Es el camino más corto en
   costo generalizado, con la espera de una sola línea. Es una aproximación: la asignación real reparte entre
   varias líneas.

Uso:    py verificacion/08_diagnostico_tranvia.py
Salida: verificacion/resultados/08_sensibilidad_transbordo.csv, 08_demanda_corredor.csv y 08_resumen.txt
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


def es_tranvia(id_ld):
    return isinstance(id_ld, str) and id_ld.startswith("RUTA TRANVIA")


def parte_tranvia(ev, r, gp):
    """parte del tranvía en las subidas por línea del Escenario 0 (misma cuenta que 06_validacion.py)."""
    lin = ev.lin.copy()
    lin["subidas_h"] = lin.id_ld.map(r["subidas"]).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs"] = 100 * val.dem / val.dem.sum()
    t = val.set_index("linea_esc0").loc["4000"]
    return round(t["mod"], 2), round(t["subidas_h"]), round(np.corrcoef(val["mod"], val["obs"])[0, 1], 3)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    # los datos se cargan una sola vez; cada variante solo rearma el grafo
    cache = {"oferta": gp.cargar_oferta()}
    cache["fac"] = gp.factores_sumo(cache["oferta"][1])
    cache["od"] = gp.cargar_demanda()
    cache["celdas"] = gp.armar_celdas()
    gp.cargar_oferta = lambda: (cache["oferta"][0].copy(), cache["oferta"][1].copy())
    gp.factores_sumo = lambda par: cache["fac"]
    gp.cargar_demanda = lambda: cache["od"]
    gp.armar_celdas = lambda: cache["celdas"]

    # A. sensibilidad del transbordo
    # "solo_bc": la parte A ya está en el CSV; se rearma solo la base para las partes B y C
    variantes = [("base (300 m, 5 min)", 300, 5.0), ("radio de transbordo 400 m", 400, 5.0),
                 ("penalización 3 min", 300, 3.0), ("400 m y 3 min", 400, 3.0)]
    if "solo_bc" in sys.argv:
        variantes = variantes[:1]
    filas, ev_base = [], None
    for nombre, radio, pen in variantes:
        gp.TRANSBORDO_M, gp.PEN_SUBIDA = radio, pen
        ev = ev_mod.Evaluador()
        r = ev.evaluar()
        ev.cerrar()
        tram, sub_tram, rl = parte_tranvia(ev, r, gp)
        filas.append({"variante": nombre, "radio_transbordo_m": radio, "penalizacion_min": pen,
                      "tranvia_%": tram, "subidas_tranvia_h": sub_tram, "observado_%": 5.37, "r_lineas": rl,
                      **{k: r["indicadores"][k] for k in ("min_puerta_a_puerta", "min_espera", "subidas_por_viaje")}})
        print(filas[-1], flush=True)
        if radio == 300 and pen == 5.0:
            ev_base = ev
    if "solo_bc" in sys.argv:
        tA = pd.read_csv(OUT / "08_sensibilidad_transbordo.csv")
    else:
        tA = pd.DataFrame(filas)
        tA.to_csv(OUT / "08_sensibilidad_transbordo.csv", index=False, encoding="utf-8-sig")

    # B. demanda con origen y destino a pie del tranvía (grafo base)
    gp.TRANSBORDO_M, gp.PEN_SUBIDA = 300, 5.0
    G, odc = ev_base.G, ev_base.odc
    tram_st = {u for u, v, e in G.edges(data=True) if e["tipo"] == "subir" and es_tranvia(e.get("id_ld"))}
    cerca = {u[1] for u, v, e in G.edges(data=True) if e["tipo"] == "acceso" and v in tram_st}
    total = odc.values.sum() - np.trace(odc.values)
    T = [c for c in odc.index if c in cerca]
    m = odc.loc[T, T].to_numpy(copy=True)
    np.fill_diagonal(m, 0)
    sub = pd.DataFrame(m, index=T, columns=T)
    dem_TT = sub.values.sum()
    sale = odc.loc[T].values.sum() - np.trace(odc.loc[T, T].values)

    # C. mejor camino con y sin tranvía para los viajes T -> T
    sin_tram = G.copy()
    sin_tram.remove_edges_from([(u, v) for u, v, e in G.edges(data=True)
                                if e["tipo"] == "subir" and es_tranvia(e.get("id_ld"))])
    filas = []
    for o in T:
        if ("O", o) not in G:
            continue
        c_con = nx.single_source_dijkstra_path_length(G, ("O", o), weight="w")
        c_sin = nx.single_source_dijkstra_path_length(sin_tram, ("O", o), weight="w")
        for d in T:
            q = sub.at[o, d]
            if q <= 0 or ("D", d) not in c_con:
                continue
            a, b = c_con[("D", d)], c_sin.get(("D", d), np.inf)
            filas.append({"origen": o, "destino": d, "viajes_h": q, "costo_con_tranvia": a, "costo_solo_bus": b,
                          "gana_tranvia": a < b - 1e-9, "ahorro_min": b - a})
    tC = pd.DataFrame(filas)
    tC.to_csv(OUT / "08_demanda_corredor.csv", index=False, encoding="utf-8-sig")
    gana = tC[tC.gana_tranvia]
    res = [
        "Diagnóstico del tranvía (08_diagnostico_tranvia.py)",
        "",
        "A. Sensibilidad del transbordo (pruebas, no cambios del modelo):",
        tA[["variante", "tranvia_%", "subidas_tranvia_h", "min_puerta_a_puerta", "r_lineas"]].to_string(index=False),
        "",
        f"B. Celdas que llegan a pie (< 600 m) al tranvía: {len(T)} de {len(odc.index)}",
        f"   Viajes que salen de esas celdas: {sale:.0f} de {total:.0f} por hora ({100 * sale / total:.1f} %)",
        f"   Viajes con origen y destino junto al tranvía: {dem_TT:.0f} por hora ({100 * dem_TT / total:.1f} % del total)",
        "",
        "C. Para esos viajes, mejor camino (costo generalizado, una sola línea por subida):",
        f"   el camino con tranvía es mejor que el de solo bus en {100 * gana.viajes_h.sum() / tC.viajes_h.sum():.0f} % de los viajes",
        f"   ahorro mediano cuando gana el tranvía: {gana.ahorro_min.median():.1f} min" if len(gana) else "   el tranvía no gana en ningún par",
        f"   techo aproximado si todos esos viajes usaran el tranvía: {gana.viajes_h.sum():.0f} subidas/h "
        f"({100 * gana.viajes_h.sum() / total:.1f} % de los viajes)",
    ]
    (OUT / "08_resumen.txt").write_text("\n".join(res), encoding="utf-8")
    print("\n".join(res))
