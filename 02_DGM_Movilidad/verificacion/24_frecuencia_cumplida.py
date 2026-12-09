"""
24_frecuencia_cumplida.py — Sensibilidad: buses con la frecuencia cumplida observada (registro G48).

En G47 se contó, de 7:00 a 8:00, el 84–92 % de los buses que supone el Escenario 0 (Pozo y Valencia 2026, dos paradas
de la Pío Bravo). Aquí se corre la línea base G39 con todos los intervalos de bus divididos por f (menos buses por
hora); el tranvía no cambia. f = 1 (línea base), 0.92, 0.88 (central), 0.84 y 0.63 (referencia extrema: cifra de la
tesis, de mediodía y tarde, que no corresponde a la hora pico).

Es solo sensibilidad: no cambia la línea base.

Uso:    py verificacion/24_frecuencia_cumplida.py
Salida: verificacion/resultados/24_frecuencia_cumplida.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
import evaluador as evm  # noqa: E402

OUT = AQUI / "resultados" / "24_frecuencia_cumplida.csv"
FACTORES = [1.0, 0.92, 0.88, 0.84, 0.63]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    ev = evm.Evaluador(bus_kmh=17.8)                       # línea base vigente (G39)
    bus = ev.lin.loc[ev.lin.modo == "bus", "id_ld"].tolist()
    filas = []
    for f in FACTORES:
        r = ev.evaluar(intervalos={k: ev.int0[k] / f for k in bus})
        t = r["totales"]
        filas.append({"f_frecuencia": f, "subidas": round(t["subidas"]), "tranvia_sub": round(t["subidas_tranvia"]),
                      "tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
                      "espera_min": round(t["espera"] / t["viajes"], 2),
                      "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2)})
        print(filas[-1], flush=True)
    ev.cerrar()
    d = pd.DataFrame(filas)
    b = d.iloc[0]
    d["dif_tranvia_sub"] = d.tranvia_sub - b.tranvia_sub
    d["dif_tranvia_%_puntos"] = (d["tranvia_%"] - b["tranvia_%"]).round(2)
    d["dif_puerta_min"] = (d.puerta_min - b.puerta_min).round(2)
    d.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
