"""
32_evolucion_versiones.py — Efecto de cada decisión del grafo de pasajeros, medido con las mismas entradas.

Análisis descriptivo para el informe técnico de la línea base (09-12-2026). No cambia nada del modelo.
Todas las variantes usan las entradas actuales (red S19 del simulador, paradas con las correcciones G14–G18 del 11-11),
así que las diferencias entre filas se deben solo a la decisión que se activa o se quita.

A. Camino acumulado: parte del grafo verificado (16-11-2026) y activa las decisiones en el orden en que se tomaron:
   P0 grafo verificado: bus a la velocidad del Escenario 0 (22.1 km/h), pesos de caminata y espera 1.0, sin límite
      UDA, una sola matriz (todos los modos), se permite ir a pie sin subir, elección todo o nada
   P1 + G24 bus a 17.8 km/h          P2 + G27 pesos 1.5 / 1.5        P3 + G32 bus ≤ 0.95 × autos medidos (UDA)
   P4 + G36 matrices por modo (día completo) y todo viaje sube al menos una vez
   P5 + G38 matrices de 7:00 a 8:00  (= v1.0, G39 con la red S19)
   P6 + G54 elección logit bus / tranvía (θ 0.262, ρ 1.5)  (= v1.1)
B. Ablación inversa: la v1.1 quitando una sola decisión cada vez.

Uso:    py verificacion/32_evolucion_versiones.py
Salida: verificacion/resultados/32_evolucion_versiones.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
p28 = importlib.import_module("28_logit_control_lineas")
evm = p28.evm
gp = evm.gp
OUT = AQUI / "resultados"
DIA = {"Bus": "matrizOD_bus_dia_2025.xlsx", "Tranvía": "matrizOD_tranvia_dia_2025.xlsx"}
HORA = dict(gp.OD_MODO)

V11 = dict(bus=17.8, pesos=1.5, uda=True, od="modo", od_mod=HORA, forzar=True, theta=0.262)
P0 = dict(bus=None, pesos=1.0, uda=False, od="todos", od_mod=HORA, forzar=False, theta=None)
PASOS = [
    ("A", "P0 grafo verificado (16-11)", {}),
    ("A", "P1 + G24 bus 17.8 km/h", dict(bus=17.8)),
    ("A", "P2 + G27 pesos 1.5 / 1.5", dict(pesos=1.5)),
    ("A", "P3 + G32 límite UDA", dict(uda=True)),
    ("A", "P4 + G36 matrices por modo (día) y subida obligada", dict(od="modo", od_mod=DIA, forzar=True)),
    ("A", "P5 + G38 matrices 7-8 h (= v1.0)", dict(od_mod=HORA)),
    ("A", "P6 + G54 logit bus/tranvía (= v1.1)", dict(theta=0.262)),
]
QUITAR = [
    ("B", "v1.1 sin G24 (bus 22.1 km/h)", dict(bus=None)),
    ("B", "v1.1 sin G27 (pesos 1.0 / 1.0)", dict(pesos=1.0)),
    ("B", "v1.1 sin G32 (sin límite UDA)", dict(uda=False)),
    ("B", "v1.1 sin G36 (una matriz, se permite ir a pie)", dict(od="todos", forzar=False)),
    ("B", "v1.1 sin G38 (matrices del día)", dict(od_mod=DIA)),
    ("B", "v1.1 sin G54 (todo o nada = v1.0)", dict(theta=None)),
]


def correr(cfg):
    gp.LIMITE_UDA = cfg["uda"]
    gp.OD_TODOS = cfg["od"] == "todos"
    gp.OD_MODO = cfg["od_mod"]
    evm.FORZAR_SUBIDA = cfg["forzar"]
    ev = evm.Evaluador(procesos=2, bus_kmh=cfg["bus"], peso_caminar=cfg["pesos"], peso_espera=cfg["pesos"],
                       theta=cfg["theta"])
    r = ev.evaluar()
    ev.cerrar()
    s = pd.Series(r["subidas"])
    t = r["totales"]
    sp, pc, n = p28.gv1(ev.lin, s)
    sp2, pc2, _ = p28.gv1(ev.lin, s, False)
    return {"tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
            "GV1_orden": round(sp, 3), "GV1_dentro25_%": round(pc), "GV1_orden_solo_bus": round(sp2, 3),
            "GV1_dentro25_solo_bus_%": round(pc2), "n_lineas": n,
            "subidas_por_viaje": round(t["subidas"] / t["viajes"], 3),
            "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2),
            "espera_min": round(t["espera"] / t["viajes"], 2), "a_bordo_min": round(t["viaje"] / t["viajes"], 2),
            "caminar_min": round((t["acceso"] + t["caminar"]) / t["viajes"], 2)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    filas, cfg = [], dict(P0)
    for parte, nombre, cambio in PASOS:
        cfg.update(cambio)
        filas.append({"parte": parte, "variante": nombre, **correr(cfg)})
        print(filas[-1], flush=True)
    for parte, nombre, cambio in QUITAR:
        filas.append({"parte": parte, "variante": nombre, **correr({**V11, **cambio})})
        print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "32_evolucion_versiones.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(d.to_string(index=False))
