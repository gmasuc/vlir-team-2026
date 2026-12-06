"""
Verificación 5: efecto de las correcciones del grafo (11-11-2026) en los indicadores y en la validación por línea.

Indicadores de la situación actual (puerta a puerta, espera, subidas por viaje, tranvía) y reparto de subidas entre
líneas frente a la demanda diaria por línea del Escenario 0 (misma cuenta que 02_grafo_pasajeros.py).
Se corre una vez por variante (cada una en su propio proceso, porque las opciones se leen al importar):
    py verificacion/05_efecto_correcciones.py                    -> con todas las correcciones
    py verificacion/05_efecto_correcciones.py sin_aproximadas    -> sin los puntos del recorrido ubicados en forma
                                                                    aproximada ni las paradas por nombre a 100 m
Salida: agrega una fila a verificacion/resultados/05_efecto_correcciones.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
OUT = AQUI / "resultados"

if __name__ == "__main__":
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    ev = ev_mod.Evaluador()
    r = ev.evaluar()
    ev.cerrar()
    lin = ev.lin.copy()
    lin["subidas_h"] = lin.id_ld.map(r["subidas"]).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs"] = 100 * val.dem / val.dem.sum()
    tram = val.set_index("linea_esc0").loc["4000"]
    fila = {"variante": "sin_aproximadas" if "sin_aproximadas" in sys.argv else "todas las correcciones",
            "paradas": ev.par.parada.nunique(), **r["indicadores"],
            "r_lineas": round(np.corrcoef(val["mod"], val["obs"])[0, 1], 3),
            "spearman_lineas": round(val["mod"].corr(val["obs"], method="spearman"), 3),
            "tranvia_modelo_%": round(tram["mod"], 1), "tranvia_esc0_%": round(tram["obs"], 1)}
    OUT.mkdir(exist_ok=True)
    f = OUT / "05_efecto_correcciones.csv"
    t = pd.concat([pd.read_csv(f), pd.DataFrame([fila])]) if f.exists() else pd.DataFrame([fila])
    t = t.drop_duplicates("variante", keep="last")
    t.to_csv(f, index=False, encoding="utf-8-sig")
    print(t.T.to_string())
