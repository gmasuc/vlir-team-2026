"""
Velocidad provisional del bus en hora pico estimada con la tesis de la UDA (registro G24, aprobada por Pedro el 01-12-2026).

Método (fijado antes de evaluar el tranvía):
  velocidad pico del bus = velocidad media del bus en el día × (velocidad pico / velocidad media del día de los taxis)
  - bus, todo el día: 19.97 km/h (GPS en 10 tramos de 1 km, Coello Salcedo y Durán Maldonado 2020, tesis UDA);
  - taxis, misma tesis: 16 unidades, 68 días, 24 h, 20 vías con IMD > 35 000; laborable pico (18-20 h) 19.46 km/h,
    media del día 21.84 km/h.
  → 19.97 × 19.46 / 21.84 = 17.79 km/h ≈ 17.8 km/h.
Contraste: velocidad comercial del Escenario 0 (vc_pico, mediana 17.2 km/h), programada de la capa de líneas (18.5),
PMEP con el mismo factor (19.98 × 0.891 = 17.8).

Luego se evalúa el grafo (todas las líneas de bus × el mismo factor; tranvía igual) y se compara con la banda de
validación del tranvía G-V2 (4.6 a 6.2 % de las subidas; criterios_validacion.md). No es una validación a ciegas:
la curva velocidad-tranvía ya se conocía (G22).

Salida: optimizacion/frecuencias/velocidad_pico_uda.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/16_velocidad_pico_uda.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

BUS_DIA_UDA = 19.97
TAXI_PICO, TAXI_DIA = 19.46, 21.84
BANDA = (4.6, 6.2)

if __name__ == "__main__":
    pico = BUS_DIA_UDA * TAXI_PICO / TAXI_DIA
    print(f"Velocidad pico estimada: {pico:.2f} km/h (factor taxis {TAXI_PICO / TAXI_DIA:.3f})", flush=True)
    casos = {"17.8 km/h (tesis UDA, provisional)": round(pico, 1),
             "17.2 km/h (vc_pico, Escenario 0)": 17.2,
             "20 km/h (todo el día, PMEP y UDA)": 20.0,
             "22.1 km/h (Escenario 0, operación)": None}
    filas = []
    for nombre, kmh in casos.items():
        ev = evm.Evaluador(bus_kmh=kmh)
        t = ev.evaluar()["totales"]
        tr = 100 * t["subidas_tranvia"] / t["subidas"]
        filas.append({"supuesto": nombre, "factor": round(ev.factor_bus, 3), "tranvia_%_subidas": round(tr, 2),
                      "subidas_tranvia_h": round(t["subidas_tranvia"]),
                      "puerta_a_puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2),
                      "en_banda_4.6_6.2": BANDA[0] <= tr <= BANDA[1]})
        ev.cerrar()
        print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(AQUI / "frecuencias" / "velocidad_pico_uda.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
