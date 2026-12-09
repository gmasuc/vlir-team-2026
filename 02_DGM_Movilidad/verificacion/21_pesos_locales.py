"""
21_pesos_locales.py — Sensibilidad de la línea base (G39) a los pesos de la encuesta local (G43).

Fuente local: Feijoo Criollo (2021), tesis de maestría, Universidad de Cuenca (preferencias declaradas, 242 hogares;
coeficientes en su anexo I). De sus modelos sin lluvia y con lluvia:
  - espera / minuto a bordo = 0.87–0.94  -> se usa 0.9
  - caminata: 5.2–7.6 min a bordo por cuadra ≈ 4–6 por minuto a pie -> 4 y 6
  - sin ventaja propia del tranvía frente al bus -> peso del tranvía 1.0
Se cambia un peso a la vez y luego todos juntos; el resto queda como en la línea base (FACTORES de 14_morris_grafo.py,
valores actuales v3). No cambia la línea base: es solo una prueba de sensibilidad.
Salida: verificacion/resultados/21_pesos_locales.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("morris", AQUI / "14_morris_grafo.py")
mo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mo)

BASE = {n: f[1] for n, f in mo.FACTORES.items()}       # línea base vigente (v3: pesos 0.6 / 1.5 / 1.5, B2 = 0)

VARIANTES = {
    "linea_base (0.6 / 1.5 / 1.5)": {},
    "solo tranvia sin ventaja (1.0)": {"peso_tranvia": 1.0},
    "solo espera local (0.9)": {"peso_espera": 0.9},
    "solo caminata local (4)": {"peso_caminar": 4.0},
    "solo caminata local (6)": {"peso_caminar": 6.0},
    "todo local (1.0 / 4 / 0.9)": {"peso_tranvia": 1.0, "peso_caminar": 4.0, "peso_espera": 0.9},
    "todo local (1.0 / 6 / 0.9)": {"peso_tranvia": 1.0, "peso_caminar": 6.0, "peso_espera": 0.9},
}


def correr(item):
    nombre, cambios = item
    mo.evm._sin_ahorro_de_energia()
    v = {**BASE, **cambios}
    r = mo.evaluar(v)
    print(nombre, {k: round(x, 3) for k, x in r.items()}, flush=True)
    return {"variante": nombre, "peso_tranvia": v["peso_tranvia"], "peso_caminar": v["peso_caminar"],
            "peso_espera": v["peso_espera"], **r}


if __name__ == "__main__":
    with Pool(7) as pool:
        filas = pool.map(correr, list(VARIANTES.items()))
    df = pd.DataFrame(filas)
    out = mo.OUT / ("21_pesos_locales.csv" if mo.evm.THETA_LOGIT is None else "21_pesos_locales_v11.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("->", out)
