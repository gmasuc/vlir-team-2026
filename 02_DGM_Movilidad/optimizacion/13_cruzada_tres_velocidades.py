"""
Evaluación cruzada de los tres frentes de frecuencias con los tres escenarios de velocidad del bus (G23, 30-11-2026).
Cada frente salió de optimizar con una velocidad (objetivos3 = 22.1 km/h, objetivos3_bus20, objetivos3_bus18.5);
aquí cada alternativa de los tres frentes se vuelve a evaluar con las tres velocidades, para saber cuáles salen bien
con cualquiera de ellas.

Para cada alternativa y velocidad: ahorro puerta a puerta frente a hoy (a la misma velocidad), cambio en las subidas
al tranvía (en % y en subidas/h), peor celda frente a hoy y si el tranvía cabe (≤ 0.7 × 285 × 6, O12).
Resumen robusto (peor caso de las tres velocidades): ahorro mínimo, aumento mínimo del tranvía, peor celda máxima y si
cumple los límites (peor celda ≤ 5 min, tranvía cabe) con las tres. La flota no depende de la velocidad (se compara con
los mismos tiempos de recorrido).
Las alternativas «robustas no dominadas» son las que ninguna otra supera a la vez en ahorro mínimo, aumento mínimo del
tranvía (subidas/h) y número de líneas que cambian, entre las que cumplen con las tres velocidades.

Salida: optimizacion/frecuencias/cruzada3/ (detalle.csv, robusto.csv, robustas_no_dominadas.csv)
Uso (desde 02_DGM_Movilidad): py optimizacion/13_cruzada_tres_velocidades.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

FR = AQUI / "frecuencias"
OUT = FR / "cruzada3"
VELOCIDADES = {"22.1": None, "20": 20.0, "18.5": 18.5}
FRENTES = {"objetivos3": "22.1", "objetivos3_bus20": "20", "objetivos3_bus18.5": "18.5"}
CAP_VEH_TRANVIA, OCUPACION, MAX_CELDA = 285, 0.7, 5.0   # igual que 05_optimizar_frecuencias.py (O8, O12)


def no_dominadas(d, cols_max, cols_min):
    v = np.column_stack([d[c].to_numpy() for c in cols_max] + [-d[c].to_numpy() for c in cols_min])
    keep = []
    for i in range(len(v)):
        dom = ((v >= v[i]).all(axis=1) & (v > v[i]).any(axis=1)).any()
        keep.append(not dom)
    return d[np.array(keep)]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    alts = []
    for origen in FRENTES:
        fr = pd.read_csv(FR / origen / "frente.csv")
        cols = [c for c in fr.columns if c.startswith("L")]
        for i, x in fr.iterrows():
            alts.append({"origen": origen, "alternativa": i, "lineas_que_cambian": int(x.lineas_que_cambian),
                         "flota": x.flota, "h": {c[1:]: float(x[c]) for c in cols}})
    filas = []
    for vel, kmh in VELOCIDADES.items():
        ev = evm.Evaluador(bus_kmh=kmh)
        lin = ev.lin[ev.lin.modo == "bus"]
        ids = lin.groupby("linea").id_ld.agg(list)
        h0 = lin.groupby("linea").intervalo_min.first()
        tramos = [k for k in ev.int0 if k.startswith("RUTA TRANVIA")]
        cap = OCUPACION * CAP_VEH_TRANVIA * 60 / max(ev.int0[k] for k in tramos)

        def evaluar(h):
            r = ev.evaluar(intervalos={k: h.get(l, h0[l]) for l in ids.index for k in ids[l]})
            t = r["totales"]
            carga = max((v for (k, _), v in r["carga"].items() if k in tramos), default=0.0)
            return (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], t["subidas_tranvia"], carga, r["costo_celda"]

        p0, s0, _, c0 = evaluar(dict(h0))
        for a in alts:
            p, s, carga, c = evaluar(a["h"])
            peor = max((c.get(k, np.inf) - v for k, v in c0.items()), default=0)
            filas.append({"origen": a["origen"], "alternativa": a["alternativa"], "velocidad": vel,
                          "ahorro_min": p0 - p, "tranvia_mas_h": s - s0, "cambio_tranvia_%": 100 * (s / s0 - 1),
                          "peor_celda_min": peor, "carga_max_tranvia": carga, "cabe_tranvia": carga <= cap})
        ev.cerrar()
        print(f"velocidad {vel} lista (hoy: {p0:.2f} min, tranvía {s0:.0f} subidas/h)", flush=True)
    d = pd.DataFrame(filas)
    d.round(3).to_csv(OUT / "detalle.csv", index=False, encoding="utf-8-sig")

    d["cumple"] = (d.peor_celda_min <= MAX_CELDA) & d.cabe_tranvia
    g = d.groupby(["origen", "alternativa"])
    rob = g.agg(ahorro_min_peor=("ahorro_min", "min"), ahorro_min_mejor=("ahorro_min", "max"),
                tranvia_mas_h_peor=("tranvia_mas_h", "min"), cambio_tranvia_pct_peor=("cambio_tranvia_%", "min"),
                cambio_tranvia_pct_mejor=("cambio_tranvia_%", "max"), peor_celda_max=("peor_celda_min", "max"),
                cumple_las_tres=("cumple", "all")).reset_index()
    info = pd.DataFrame([{k: a[k] for k in ("origen", "alternativa", "lineas_que_cambian", "flota")} for a in alts])
    rob = rob.merge(info, on=["origen", "alternativa"])
    rob.round(3).to_csv(OUT / "robusto.csv", index=False, encoding="utf-8-sig")
    ok = rob[rob.cumple_las_tres & (rob.lineas_que_cambian > 0)]
    nd = no_dominadas(ok, ["ahorro_min_peor", "tranvia_mas_h_peor"], ["lineas_que_cambian"])
    nd = nd.drop_duplicates(subset=["ahorro_min_peor", "tranvia_mas_h_peor", "lineas_que_cambian"])
    nd = nd.sort_values(["lineas_que_cambian", "ahorro_min_peor"])
    nd.round(3).to_csv(OUT / "robustas_no_dominadas.csv", index=False, encoding="utf-8-sig")
    print(f"alternativas: {len(rob)}; cumplen con las tres velocidades: {int(rob.cumple_las_tres.sum())}; "
          f"robustas no dominadas: {len(nd)}")
    print(nd.round(2).to_string(index=False))
