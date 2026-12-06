"""
Escribe los intervalos de las alternativas finalistas para verificarlas en SUMO (aprobadas por Pedro el 26-11-2026).
Las alternativas salen del frente del supuesto actual (frecuencias/objetivos3/frente.csv), elegidas con la evaluación
cruzada (07_evaluacion_cruzada.py):
  A: 1 línea (100 de 6 a 10 min): tranvía +25 % con el mismo tiempo del pasajero;
  B: 4 líneas: mayor ahorro con pocos cambios (-0.3 min);
  C: 6 líneas: ahorro algo mayor (-0.36 min);
  D: 9 líneas: tranvía +44 % con el mismo tiempo del pasajero.
También escribe «esc0», la situación de hoy con los intervalos del Escenario 0 que usa el optimizador, porque la base de
SUMO usa los de la capa de líneas (distintos en varias líneas): así la comparación en SUMO es de igual a igual.
Salida: optimizacion/frecuencias/finalistas/<nombre>.csv (linea, intervalo_min), que lee 09_buses.py con la opción
        de frecuencias <nombre> (p. ej. «py simulacion_sumo/09_buses.py ambos calibrada altA ...»).
"""
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
FR = AQUI / "frecuencias"
OUT = FR / "finalistas"
OUT.mkdir(exist_ok=True)
f = pd.read_csv(FR / "objetivos3" / "frente.csv")
hoy = pd.read_csv(FR / "objetivos3" / "lineas_hoy.csv", dtype={"linea": str}).set_index("linea").intervalo_hoy
CRITERIOS = {
    "altA": (f.lineas_que_cambian == 1) & (f["cambio_tranvia_%"] > 20),
    "altB": (f.lineas_que_cambian == 4) & (f.ahorro_min > 0.25),
    "altC": (f.lineas_que_cambian == 6) & (f.ahorro_min > 0.3),
    "altD": (f.lineas_que_cambian == 9) & f["cambio_tranvia_%"].between(40, 50),
}
pd.DataFrame({"linea": hoy.index, "intervalo_min": hoy.values}).to_csv(OUT / "esc0.csv", index=False)
filas = []
for nombre, cond in CRITERIOS.items():
    assert cond.sum() == 1, (nombre, cond.sum())
    r = f[cond].iloc[0]
    h = pd.Series({l: float(r[f"L{l}"]) for l in hoy.index})
    pd.DataFrame({"linea": h.index, "intervalo_min": h.values}).to_csv(OUT / f"{nombre}.csv", index=False)
    cambios = ", ".join(f"{l}: {hoy[l]:g} a {h[l]:g}" for l in hoy.index if h[l] != hoy[l])
    filas.append({"alternativa": nombre, "lineas_que_cambian": int(r.lineas_que_cambian), "ahorro_min": r.ahorro_min,
                  "cambio_tranvia_%": r["cambio_tranvia_%"], "flota": r.flota, "cambios": cambios})
res = pd.DataFrame(filas)
res.to_csv(OUT / "finalistas.csv", index=False, encoding="utf-8-sig")
print(res.to_string(index=False))
