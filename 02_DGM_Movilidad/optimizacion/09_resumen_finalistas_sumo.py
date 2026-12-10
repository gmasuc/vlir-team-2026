"""
Resume la verificación en SUMO de las finalistas (O15, O16): base esc0 y alternativas altA..altD, con la semilla por
defecto y las semillas 2 y 3 (simulacion_sumo/correr_finalistas.ps1 y correr_finalistas_semillas.ps1).
Para cada semilla compara la alternativa con la base de la MISMA semilla (así se descuenta el azar común).
Salida: optimizacion/frecuencias/finalistas/sumo_por_semilla.csv y sumo_resumen.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/09_resumen_finalistas_sumo.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
CARP = BASE / "simulacion_sumo" / "buses" / "calibrada_{}_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc{}"
OUT = BASE / "optimizacion" / "frecuencias" / "finalistas"
ALTS = ["esc0", "altA", "altB", "altC", "altD", "altE", "altF"]   # altE y altF: O19 (01-12-2026, correr_finalistas_robustas.ps1)
SEMILLAS = {"": "por defecto", "_seed2": "2", "_seed3": "3"}
LINEAS = ["9", "34", "100", "2", "5", "13B", "6", "10", "23", "1", "16"]   # líneas que más cambian en las finalistas

filas = []
for a in ALTS:
    for suf, sem in SEMILLAS.items():
        c = Path(str(CARP).format(a, suf))
        if not (c / "resumen_escenario.csv").exists():      # con la red S19 (09-12-2026) solo se repitieron esc0, A, E y F
            continue
        r = pd.read_csv(c / "resumen_escenario.csv").iloc[0]
        v = pd.read_csv(c / "velocidad_lineas.csv", index_col=0)
        v = v[(v.modo == "bus") & ~v.sospechosa].groupby("linea").kmh_sim.mean()
        filas.append({"alternativa": a, "semilla": sem, "auto_min": r.auto_viaje_min, "bus_flota_kmh": r.bus_kmh_flota,
                      "bus_mediana_kmh": r.bus_kmh_mediana, "buses_terminan_%": r["buses_terminan_%"],
                      "teletransportes": r.teletransportes, **{f"L{l}_kmh": v.get(l) for l in LINEAS}})
d = pd.DataFrame(filas)
base = d[d.alternativa == "esc0"].set_index("semilla")
for col in ["auto_min", "bus_flota_kmh", "teletransportes"] + [f"L{l}_kmh" for l in LINEAS]:
    d["dif_" + col] = d[col] - d.semilla.map(base[col])
d.round(2).to_csv(OUT / "sumo_por_semilla.csv", index=False, encoding="utf-8-sig")
cols = [c for c in d if c.startswith("dif_")]
res = d.groupby("alternativa")[cols].agg(["mean", "min", "max"]).round(2)
res.to_csv(OUT / "sumo_resumen.csv", encoding="utf-8-sig")
print(d[["alternativa", "semilla", "auto_min", "bus_flota_kmh", "teletransportes", "L9_kmh", "L34_kmh"]].to_string(index=False))
print(res.T.to_string())
