"""
Irregularidad de los buses en SUMO (registro G5): coeficiente de variación (CV) de los intervalos entre llegadas de buses
de una misma línea y sentido a cada parada, en la corrida de la línea base.

Hasta el 03-12-2026 el archivo optimizacion/grafo_pasajeros/regularidad_sumo.csv no tenía programa que lo generara;
este programa lo reconstruye (se comprobó contra el archivo anterior con las salidas de SUMO del 04-11-2026).

Por línea-sentido («ruta», p. ej. L100_Ida):
  - en cada parada, intervalos entre llegadas sucesivas de 7:00 a 8:30 (se necesitan al menos 4 llegadas);
  - cv_mediana: mediana, entre paradas, del CV (desviación / media) de esos intervalos;
  - cv_ultima_mitad: lo mismo solo con la segunda mitad de las paradas del recorrido (no la usa el grafo; puede diferir
    de la definición del archivo anterior, que no se pudo reproducir: las demás columnas coinciden exactamente);
  - h: mediana, entre paradas, del intervalo medio (min); paradas: número de paradas medidas.
Uso (desde 02_DGM_Movilidad): py optimizacion/17_regularidad_sumo.py [archivo paradas_salida.xml] [salida.csv]
  por defecto lee la corrida RUN de 02_grafo_pasajeros.py y escribe grafo_pasajeros/regularidad_sumo.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
gp = importlib.import_module("02_grafo_pasajeros")
INI, FIN = 7 * 3600, 8.5 * 3600


def regularidad(archivo):
    filas = []
    for _, el in ET.iterparse(archivo):
        if el.tag == "stopinfo" and el.get("busStop"):
            filas.append((el.get("id"), el.get("busStop"), float(el.get("started"))))
        el.clear()
    s = pd.DataFrame(filas, columns=["veh", "stop", "llega"])
    s["ruta"] = s.veh.str.rsplit(".", n=1).str[0]                    # "L100_Ida.3" -> "L100_Ida"
    s = s[(s.llega >= INI) & (s.llega <= FIN)]
    # orden de las paradas en el recorrido: hora media de llegada relativa a la salida de cada bus
    s["rel"] = s.llega - s.groupby("veh").llega.transform("min")
    out = {}
    for ruta, g in s.groupby("ruta"):
        orden = g.groupby("stop").rel.median().sort_values().index.tolist()
        cv, h = {}, {}
        for p, gp_ in g.groupby("stop"):
            t = np.sort(gp_.llega.values)
            if len(t) < 4:
                continue
            d = np.diff(t) / 60
            if d.mean() <= 0:
                continue
            cv[p] = d.std() / d.mean()
            h[p] = d.mean()
        if not cv:
            continue
        medidas = [p for p in orden if p in cv]
        mitad = medidas[len(medidas) // 2:]
        out[ruta] = {"paradas": len(medidas), "cv_mediana": float(np.median([cv[p] for p in medidas])),
                     "cv_ultima_mitad": float(np.median([cv[p] for p in mitad])),
                     "h": float(np.median([h[p] for p in medidas]))}
    d = pd.DataFrame(out).T
    d.index.name = "ruta"
    d["paradas"] = d.paradas.astype(int)
    return d


if __name__ == "__main__":
    entrada = Path(sys.argv[1]) if len(sys.argv) > 1 else gp.RUN / "paradas_salida.xml"
    salida = Path(sys.argv[2]) if len(sys.argv) > 2 else AQUI / "grafo_pasajeros" / "regularidad_sumo.csv"
    d = regularidad(entrada)
    d.to_csv(salida, encoding="utf-8-sig")
    print(f"{len(d)} rutas -> {salida}")
    bus = d[~d.index.str.contains("TRANVIA") & (d.paradas >= 5)]
    print(f"CV mediana buses (rutas con >= 5 paradas): {bus.cv_mediana.median():.2f}; tranvía: "
          f"{d[d.index.str.contains('TRANVIA')].cv_mediana.median():.2f}")
