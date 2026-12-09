"""
18_tiempo_parada.py — Tiempo de detención del bus en cada parada según los pasajeros (registro S20, prueba).

Para cada línea y parada: subidas y bajadas en la hora pico (7:00-8:00) del grafo de la línea base (G39), divididas
por los buses por hora de la línea, y el modelo medido en Cuenca por Pozo y Valencia (2026, UDA; Modelo 2 general,
371 detenciones, R² 0.70):
    segundos = P(detenerse) × 3.087 + 2.572 × subidas por bus + 0.803 × bajadas por bus
    P(detenerse) = 1 − exp(−(subidas + bajadas por bus))     (un bus sin pasajeros que suban o bajen pasa de largo)
El tranvía no cambia (30 s en 09_buses.py).

Uso:    py optimizacion/18_tiempo_parada.py
Salida: simulacion_sumo/red/tiempo_parada_demanda.csv  (lo lee 09_buses.py con la opción parada_demanda)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from evaluador import Evaluador  # noqa: E402

SALIDA = AQUI.parent / "simulacion_sumo" / "red" / "tiempo_parada_demanda.csv"
B0, B_SUBE, B_BAJA = 3.087, 2.572, 0.803          # Pozo y Valencia (2026), Tabla 21, modelo general

if __name__ == "__main__":
    ev = Evaluador(bus_kmh=17.8)                  # línea base vigente (G39)
    aristas, _ = ev.aristas_con_flujo()
    ev.cerrar()

    sube, baja = {}, {}
    for a, b, e, v in aristas:
        if e["tipo"] == "subir":                   # ("S", parada) -> ("R", línea, orden)
            sube[(e["id_ld"], a[1])] = sube.get((e["id_ld"], a[1]), 0.0) + v
        elif e["tipo"] == "bajar":                 # ("R", línea, orden) -> parada
            baja[(e["id_ld"], b[1])] = baja.get((e["id_ld"], b[1]), 0.0) + v
    lin = ev.lin.set_index("id_ld")
    filas = []
    for (k, p) in sorted(set(sube) | set(baja)):
        if lin.loc[k, "modo"] != "bus":
            continue
        bh = 60.0 / lin.loc[k, "intervalo_min"]
        s, b = sube.get((k, p), 0.0) / bh, baja.get((k, p), 0.0) / bh
        p_parar = 1 - np.exp(-(s + b))
        filas.append({"id_ld": k, "parada": str(p), "buses_h": round(bh, 2), "sube_bus": round(s, 3),
                      "baja_bus": round(b, 3), "p_parar": round(p_parar, 3),
                      "segundos": round(p_parar * B0 + B_SUBE * s + B_BAJA * b, 1)})
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA, index=False, encoding="utf-8-sig")
    print(f"{len(t)} paradas-línea; segundos: media {t.segundos.mean():.1f}, mediana {t.segundos.median():.1f}, "
          f"máx {t.segundos.max():.1f}; paradas con > 20 s: {(t.segundos > 20).sum()}")
    print("tiempo detenido por recorrido (min):", t.groupby("id_ld").segundos.sum().div(60).describe().round(1).to_dict())
    print("antes (10 s fijos, mismas paradas):", (t.groupby("id_ld").size() * 10 / 60).describe().round(1).to_dict())
    print("->", SALIDA)
