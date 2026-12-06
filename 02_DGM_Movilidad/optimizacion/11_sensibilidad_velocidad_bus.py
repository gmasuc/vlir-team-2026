"""
Sensibilidad del tranvía a la velocidad de los buses en el grafo de pasajeros (aprobada por Pedro el 27-11-2026).

Pregunta: si los buses van más lentos que la velocidad observada del Escenario 0 (mediana 22.0 km/h en hora pico),
¿la parte de las subidas que va al tranvía se acerca al 5.4 % observado?
Referencias externas de la velocidad del bus en Cuenca:
  - Municipalidad de Cuenca, «Bases para un nuevo modelo de transporte público» (PMEP, ~2014): velocidad comercial
    media del sistema 19.98 km/h (todo el día, red anterior al tranvía);
  - Durán Maldonado (2020), tesis de la Universidad del Azuay: 19.97 km/h (GPS en tramos de 1 km de 10 líneas);
  - modelo calibrado de SUMO: 15.5 km/h (mediana de las líneas, zona piloto).
Es una prueba de sensibilidad: todas las líneas de bus se multiplican por el mismo factor (se conservan sus
diferencias); el tranvía no cambia (18.9 km/h, Escenario 0). No ajusta el modelo.

Salida: optimizacion/frecuencias/sensibilidad_velocidad_bus.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/11_sensibilidad_velocidad_bus.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

gp = evm.gp
OBS_TRANVIA = 5.4          # % de las subidas en el tranvía (observado; criterios_validacion.md)
OBJETIVOS_KMH = {"Escenario 0 (actual)": None, "20 km/h (Municipalidad y tesis UDA)": 20.0,
                 "18.5 km/h (programada, capa de líneas DGM)": 18.5, "18 km/h": 18.0, "15.5 km/h (SUMO)": 15.5}


class EvaluadorEscalado(evm.Evaluador):
    def __init__(self, factor):
        orig = gp.cargar_oferta

        def cargar():
            lin, par = orig()
            bus = lin.modo == "bus"
            lin.loc[bus, "kmh"] = lin.loc[bus, "kmh"] * factor
            return lin, par

        gp.cargar_oferta = cargar
        try:
            super().__init__()
        finally:
            gp.cargar_oferta = orig


if __name__ == "__main__":
    lin, _ = gp.cargar_oferta()
    mediana = lin.loc[lin.modo == "bus"].drop_duplicates("linea").kmh.median()
    filas = []
    for nombre, kmh in OBJETIVOS_KMH.items():
        f = 1.0 if kmh is None else kmh / mediana
        ev = EvaluadorEscalado(f)
        r = ev.evaluar()
        t = r["totales"]
        filas.append({"supuesto": nombre, "factor": round(f, 3), "bus_mediana_kmh": round(mediana * f, 1),
                      "tranvia_%_subidas": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
                      "subidas_tranvia_h": round(t["subidas_tranvia"]),
                      "puerta_a_puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2)})
        ev.cerrar()
        print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    d["observado_%"] = OBS_TRANVIA
    d.to_csv(AQUI / "frecuencias" / "sensibilidad_velocidad_bus.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
