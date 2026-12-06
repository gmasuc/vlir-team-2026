"""
Evalúa la situación de hoy y las 4 finalistas (A–D) con los tres escenarios de velocidad del bus (G23, aprobados por
Pedro el 30-11-2026). Cada escenario escala todas las líneas de bus para que su mediana sea:
  - 22.1 km/h: Escenario 0 de la DGM (lo actual, sin escalar);
  - 20 km/h:   Municipalidad de Cuenca, PMEP (~2014; 19.98 km/h) y Durán Maldonado (2020, tesis UDA; 19.97 km/h);
  - 18.5 km/h: velocidad programada de la capa de líneas de la DGM.
El tranvía no cambia (18.9 km/h, Escenario 0). Pregunta: ¿las finalistas siguen siendo buenas con cualquiera de las
tres velocidades? (las finalistas salieron de la optimización con 22.1 km/h).

Salida: optimizacion/frecuencias/finalistas/tres_velocidades.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/12_finalistas_tres_velocidades.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

FIN = AQUI / "frecuencias" / "finalistas"
ESCENARIOS = {"22.1 km/h (Escenario 0)": None, "20 km/h (PMEP y tesis UDA)": 20.0,
              "18.5 km/h (programada DGM)": 18.5}
ALTS = ["altA", "altB", "altC", "altD"]
CAP_VEH_TRANVIA, OCUPACION = 285, 0.7   # igual que 05_optimizar_frecuencias.py (O12)


def indicadores(ev, h_linea):
    lin = ev.lin[ev.lin.modo == "bus"]
    ids = lin.groupby("linea").id_ld.agg(list)
    r = ev.evaluar(intervalos={k: float(h_linea[l]) for l in ids.index if l in h_linea for k in ids[l]})
    t = r["totales"]
    tramos = [k for k in ev.int0 if k.startswith("RUTA TRANVIA")]
    carga = max((v for (k, _), v in r["carga"].items() if k in tramos), default=0.0)
    return {"puerta": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
            "subidas_tranvia": t["subidas_tranvia"], "pct_tranvia": 100 * t["subidas_tranvia"] / t["subidas"],
            "carga_tranvia": carga, "celdas": r["costo_celda"]}


if __name__ == "__main__":
    hoy = pd.read_csv(FIN / "esc0.csv", dtype={"linea": str}).set_index("linea").intervalo_min
    alts = {a: pd.read_csv(FIN / f"{a}.csv", dtype={"linea": str}).set_index("linea").intervalo_min for a in ALTS}
    filas = []
    for nombre, kmh in ESCENARIOS.items():
        ev = evm.Evaluador(bus_kmh=kmh)
        tramos = [k for k in ev.int0 if k.startswith("RUTA TRANVIA")]
        cap = OCUPACION * CAP_VEH_TRANVIA * 60 / max(ev.int0[k] for k in tramos)
        i0 = indicadores(ev, hoy)
        filas.append({"velocidad_bus": nombre, "factor": round(ev.factor_bus, 3), "alternativa": "hoy",
                      "puerta_min": round(i0["puerta"], 2), "ahorro_min": 0.0, "tranvia_%_subidas": round(i0["pct_tranvia"], 2),
                      "cambio_tranvia_%": 0.0, "carga_max_tranvia": round(i0["carga_tranvia"]),
                      "cabe_tranvia": i0["carga_tranvia"] <= cap, "peor_celda_min": 0.0})
        print(filas[-1], flush=True)
        for a, h in alts.items():
            i = indicadores(ev, h)
            peor = max((i["celdas"].get(c, float("inf")) - v for c, v in i0["celdas"].items()), default=0)
            filas.append({"velocidad_bus": nombre, "factor": round(ev.factor_bus, 3), "alternativa": a,
                          "puerta_min": round(i["puerta"], 2), "ahorro_min": round(i0["puerta"] - i["puerta"], 3),
                          "tranvia_%_subidas": round(i["pct_tranvia"], 2),
                          "cambio_tranvia_%": round(100 * (i["subidas_tranvia"] / i0["subidas_tranvia"] - 1), 1),
                          "carga_max_tranvia": round(i["carga_tranvia"]), "cabe_tranvia": i["carga_tranvia"] <= cap,
                          "peor_celda_min": round(peor, 2)})
            print(filas[-1], flush=True)
        ev.cerrar()
    d = pd.DataFrame(filas)
    d["capacidad_tranvia"] = round(cap)
    d.to_csv(FIN / "tres_velocidades.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
