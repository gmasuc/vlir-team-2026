"""
Prueba (no adoptada) de la velocidad del bus limitada con la relación bus/auto medida en Cuenca (registro G31, 02-12-2026).

El manual TCQSM (TCRP 165) no se pudo consultar (el servidor de TRB rechaza la conexión). En su lugar se usa una medición
local publicada: Coello y Durán (2020), Universidad del Azuay, que midió buses (Tabla II, GPS, promedio del día) y taxis
(Tabla IV, valle 10-12 h y pico 18-20 h) en las mismas avenidas. Relación bus/taxi por avenida = bus del día /
promedio taxi (valle, pico):
    Don Bosco (línea 25) 0.91 · Fray V. Solano (5) 0.98 · Calle Larga (10) 0.87 · Huayna Cápac (15) 0.65 ·
    12 de Abril (22) 1.04 · Av. España (Nulti) 1.68 (tramo periurbano de la línea Nulti, fuera de las vías de taxis)
Mediana con las 6: 0.95; sin Nulti: 0.91. Se prueban 0.91, 0.95 y 1.0 (bus = auto, límite físico).

En cada tramo de bus que corre por una de las 20 avenidas de la Tabla IV (asignación de 17_velocidad_por_avenida.py),
la velocidad del bus no supera r × taxi en hora pico. El resto de la red queda como en la línea base (G27, 17.8 km/h).
Uso (desde 02_DGM_Movilidad): py verificacion/18_bus_relativo_taxi.py [escribir]
  escribir = solo genera optimizacion/grafo_pasajeros/limite_bus_uda.csv (r = 0.95, adoptado en la línea base, G32)
Salida: verificacion/resultados/18_bus_relativo_taxi.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"
spec = importlib.util.spec_from_file_location("v17", BASE / "verificacion" / "17_velocidad_por_avenida.py")
v17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v17)

PARES = {"don bosco": (22.07, "don bosco"), "solano": (19.83, "solano"), "calle larga": (12.75, "calle larga"),
         "huayna": (13.83, "huayna"), "12 de abril": (21.84, "12 de abril"), "espana (Nulti)": (35.74, "espana")}


def relaciones():
    r = {k: b / ((v17.UDA_TAXI[t][0] + v17.UDA_TAXI[t][1]) / 2) for k, (b, t) in PARES.items()}
    return pd.Series(r)


def evaluar(r_bus):
    gp.BUS_TRAFICO = r_bus is not None
    gp._TRAFICO.clear()
    if r_bus is not None:
        tr = pd.read_csv(OUT / "17_tramos_avenida.csv", dtype={"a": str, "b": str})
        gp._TRAFICO.update({(x.id_ld, x.a, x.b): r_bus * v17.UDA_TAXI[x.avenida][1] for x in tr.itertuples()})
    gp.B2_MEZCLA = 1.0
    ev = evm.Evaluador(procesos=1, bus_kmh=17.8)
    t = ev.evaluar()["totales"]
    # velocidad resultante del bus en Av. de las Américas y Av. España (media armónica ponderada por largo)
    tr = pd.read_csv(OUT / "17_tramos_avenida.csv", dtype={"a": str, "b": str}).set_index(["id_ld", "a", "b"])
    par = ev.par.set_index(["id_ld", "k"])
    vel = {}
    for a, b, e in ev.G.edges(data=True):
        if e.get("tipo") == "viajar" and not e["id_ld"].startswith("RUTA TRANVIA"):
            k, i = e["id_ld"], e["tramo"]
            key = (k, par.loc[(k, i)].parada, par.loc[(k, i + 1)].parada)
            if key in tr.index:
                vel.setdefault(tr.loc[key, "avenida"], []).append((tr.loc[key, "largo_m"], e["min_real"]))
    ev.cerrar()
    gp._TRAFICO.clear()
    gp.BUS_TRAFICO = False

    def kmh(av):
        L = vel.get(av, [])
        return sum(x for x, _ in L) / 1000 / (sum(m for _, m in L) / 60) if L else None
    return {"r_bus_taxi": r_bus if r_bus is not None else "sin límite (línea base)",
            "tranvia_%": 100 * t["subidas_tranvia"] / t["subidas"], "subidas_tranvia_h": t["subidas_tranvia"],
            "puerta_min": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
            "bus_americas_kmh": kmh("americas"), "bus_espana_kmh": kmh("espana"), "bus_huayna_kmh": kmh("huayna")}


R_BASE = 0.95          # adoptado por Pedro el 02-12-2026 (G32): mediana de las 6 avenidas
LIMITE_CSV = BASE / "optimizacion" / "grafo_pasajeros" / "limite_bus_uda.csv"


def escribir_limite():
    """archivo que lee 02_grafo_pasajeros.py (opción por defecto; `sin_limite_uda` la apaga)"""
    tr = pd.read_csv(OUT / "17_tramos_avenida.csv", dtype={"a": str, "b": str})
    tr["taxi_pico_kmh"] = tr.avenida.map(lambda a: v17.UDA_TAXI[a][1])
    tr["kmh_max"] = (R_BASE * tr.taxi_pico_kmh).round(2)
    tr[["id_ld", "a", "b", "avenida", "taxi_pico_kmh", "kmh_max"]].to_csv(LIMITE_CSV, index=False, encoding="utf-8-sig")
    print("límites escritos:", len(tr), "tramos ->", LIMITE_CSV)


def main():
    if "escribir" in sys.argv:
        escribir_limite()
        return
    evm._sin_ahorro_de_energia()
    gp.LIMITE_UDA = False                 # la prueba compara contra la red sin el límite
    rel = relaciones()
    print("relación bus/taxi (UDA):", rel.round(2).to_dict(), "| mediana", round(rel.median(), 2),
          "| sin Nulti", round(rel.drop("espana (Nulti)").median(), 2))
    filas = [evaluar(r) for r in (None, 0.91, 0.95, 1.0)]
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "18_bus_relativo_taxi.csv", index=False, encoding="utf-8-sig")
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
