"""
Escribe las nuevas finalistas para SUMO, elegidas con la evaluación cruzada de las tres velocidades del bus
(13_cruzada_tres_velocidades.py, registro O19; aprobadas por Pedro el 01-12-2026). Cifras en el peor caso de las tres
velocidades:
  altE «gana-gana»: objetivos3 n.º 7, 10 líneas, ahorro 0.44 min y tranvía +78 subidas/h;
  altF «tranvía sin costo»: objetivos3_bus18.5 n.º 37, 17 líneas, ahorro 0.02 min y tranvía +371 subidas/h;
  la tercera, «cambio mínimo», es altA (ya verificada en SUMO con tres semillas).
Salida: optimizacion/frecuencias/finalistas/altE.csv y altF.csv (linea, intervalo_min), que lee 09_buses.py.
Uso (desde 02_DGM_Movilidad): py optimizacion/14_finalistas_robustas.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
FR = AQUI / "frecuencias"
OUT = FR / "finalistas"
ELEGIDAS = {"altE": ("objetivos3", 7), "altF": ("objetivos3_bus18.5", 37)}
hoy = pd.read_csv(FR / "objetivos3" / "lineas_hoy.csv", dtype={"linea": str}).set_index("linea").intervalo_hoy
rob = pd.read_csv(FR / "cruzada3" / "robusto.csv")
filas = []
for nombre, (origen, i) in ELEGIDAS.items():
    x = pd.read_csv(FR / origen / "frente.csv").iloc[i]
    h = pd.Series({l: float(x["L" + l]) for l in hoy.index})
    pd.DataFrame({"linea": h.index, "intervalo_min": h.values}).to_csv(OUT / f"{nombre}.csv", index=False)
    r = rob[(rob.origen == origen) & (rob.alternativa == i)].iloc[0]
    cambios = ", ".join(f"{l}: {hoy[l]:g} a {h[l]:g}" for l in hoy.index if h[l] != hoy[l])
    filas.append({"alternativa": nombre, "origen": f"{origen} n.º {i}", "lineas_que_cambian": int(r.lineas_que_cambian),
                  "ahorro_min_peor": round(r.ahorro_min_peor, 2), "tranvia_mas_h_peor": round(r.tranvia_mas_h_peor),
                  "cambio_tranvia_%": f"{r.cambio_tranvia_pct_peor:.0f} a {r.cambio_tranvia_pct_mejor:.0f}",
                  "peor_celda_max": round(r.peor_celda_max, 2), "flota": round(r.flota, 1), "cambios": cambios})
d = pd.DataFrame(filas)
d.to_csv(OUT / "finalistas_robustas.csv", index=False, encoding="utf-8-sig")
print(d.to_string(index=False))
