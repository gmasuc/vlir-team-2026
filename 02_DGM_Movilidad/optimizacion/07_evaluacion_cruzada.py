"""
Evaluación cruzada de las alternativas de frecuencias con los dos supuestos de velocidad del bus (G21).
Cada frente de 05_optimizar_frecuencias.py (objetivos3 = supuesto actual, objetivos3_b2 = supuesto B2) se vuelve a
evaluar con el supuesto con que se corre ESTE programa, para saber qué alternativas salen bien con los dos.

Uso (desde 02_DGM_Movilidad; una vez por supuesto, porque 02_grafo_pasajeros lee la opción al importarse):
    py optimizacion/07_evaluacion_cruzada.py            -> supuesto actual
    py optimizacion/07_evaluacion_cruzada.py bus_trafico -> supuesto B2
Salida: optimizacion/frecuencias/cruzada/cruzada_<actual|b2>.csv (una fila por alternativa de los dos frentes, más hoy)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from evaluador import Evaluador  # noqa: E402

B2 = "bus_trafico" in sys.argv
FR = AQUI / "frecuencias"
OUT = FR / "cruzada"
CAP_VEH_TRANVIA, OCUPACION = 285, 0.7   # igual que 05_optimizar_frecuencias.py (O12)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev = Evaluador()
    lin = ev.lin[ev.lin.modo == "bus"]
    info = lin.groupby("linea").agg(id_ld=("id_ld", list), h0=("intervalo_min", "first"))
    tramos_tranvia = [k for k in ev.int0 if k.startswith("RUTA TRANVIA")]
    cap = OCUPACION * CAP_VEH_TRANVIA * 60 / max(ev.int0[k] for k in tramos_tranvia)

    def evaluar(h_linea):
        r = ev.evaluar(intervalos={k: h for l, h in h_linea.items() for k in info.loc[l, "id_ld"]})
        t = r["totales"]
        return r, {"puerta_min": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
                   "subidas_tranvia": t["subidas_tranvia"],
                   "carga_max_tranvia": max((v for (k, _), v in r["carga"].items() if k in tramos_tranvia),
                                            default=0.0)}

    r0, hoy = evaluar(dict(info.h0))
    c0 = r0["costo_celda"]
    filas = [{"origen": "hoy", "alternativa": 0, **hoy, "peor_celda_min": 0.0, "lineas_que_cambian": 0}]
    for origen in ["objetivos3", "objetivos3_b2"]:
        fr = pd.read_csv(FR / origen / "frente.csv")
        cols = [c for c in fr.columns if c.startswith("L") and c[1:] in info.index]
        for i, x in fr.iterrows():
            h = {c[1:]: float(x[c]) for c in cols}
            r, ind = evaluar(h)
            peor = max((r["costo_celda"].get(c, np.inf) - v for c, v in c0.items()), default=0)
            filas.append({"origen": origen, "alternativa": i, **ind, "peor_celda_min": peor,
                          "lineas_que_cambian": int(x.lineas_que_cambian), **{c: x[c] for c in cols}})
        print(origen, "listo", flush=True)
    d = pd.DataFrame(filas)
    d["ahorro_min"] = hoy["puerta_min"] - d.puerta_min
    d["cambio_tranvia_%"] = 100 * (d.subidas_tranvia / hoy["subidas_tranvia"] - 1)
    d["cabe_tranvia"] = d.carga_max_tranvia <= cap
    d.round(3).to_csv(OUT / f"cruzada_{'b2' if B2 else 'actual'}.csv", index=False, encoding="utf-8-sig")
    print(f"supuesto {'B2' if B2 else 'actual'}: hoy {hoy}; capacidad {cap:.0f}")
    ev.cerrar()
