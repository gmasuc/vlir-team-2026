"""
Validación 7: sensibilidad del grafo a los pesos del costo generalizado (decisión D5, aprobada el 12-11-2026).

El grafo pesa igual un minuto a pie, esperando o en el bus (1.0) y el del tranvía en 0.6. La TAG M3.2 (Tabla 1, p. 20)
da rangos de 1.5-2.0 (a pie), 1.5-2.5 (espera) y 0.7-1.1 (tranvía). Esta prueba NO reemplaza los pesos: mira si los
resultados y la validación por línea cambian con los valores del rango más cercanos a los actuales.

Variantes fijadas antes de mirar (cada una en su propio proceso, porque el peso del tranvía se lee al importar):
    py verificacion/07_sensibilidad_pesos.py                                   -> actual (1.0 / 1.0 / 0.6)
    py verificacion/07_sensibilidad_pesos.py caminar1.5 espera1.5 tranvia0.7   -> TAG, los tres juntos
    py verificacion/07_sensibilidad_pesos.py caminar1.5                        -> solo caminata
    py verificacion/07_sensibilidad_pesos.py espera1.5                         -> solo espera
    py verificacion/07_sensibilidad_pesos.py tranvia0.7                        -> solo tranvía
Salida: agrega una fila a verificacion/resultados/07_sensibilidad_pesos.csv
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


def arg(nombre, defecto):
    return next((float(a[len(nombre):]) for a in sys.argv if a.startswith(nombre)), defecto)


if __name__ == "__main__":
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    ev = ev_mod.Evaluador(peso_caminar=arg("caminar", 1.0), peso_espera=arg("espera", 1.0))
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
    grandes = val[val.obs / 100 * val.subidas_h.sum() >= 150]
    p = ev.pesos
    fila = {"variante": f"caminar {p['caminar']} / espera {p['espera']} / tranvía {p['tranvia']}", **p,
            **r["indicadores"],
            "tranvia_modelo_%": round(val.set_index("linea_esc0").loc["4000", "mod"], 2),
            "r_lineas": round(np.corrcoef(val["mod"], val["obs"])[0, 1], 3),
            "spearman_lineas": round(val["mod"].corr(val["obs"], method="spearman"), 3),
            "G-V1_lineas_dentro_25%": round(100 * ((grandes["mod"] - grandes.obs).abs() / grandes.obs < 0.25).mean(), 1)}
    OUT.mkdir(exist_ok=True)
    f = OUT / "07_sensibilidad_pesos.csv"
    t = pd.concat([pd.read_csv(f), pd.DataFrame([fila])]) if f.exists() else pd.DataFrame([fila])
    t = t.drop_duplicates("variante", keep="last")
    t.to_csv(f, index=False, encoding="utf-8-sig")
    print(t.T.to_string())
