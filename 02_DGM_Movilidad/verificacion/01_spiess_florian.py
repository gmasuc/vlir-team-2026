"""
Verificación 1: ¿el algoritmo de estrategias óptimas del proyecto reproduce el ejemplo publicado de Spiess y Florian?

Ejemplo de Spiess, H. y Florian, M. (1989), "Optimal strategies: a new assignment model for transit networks",
Transportation Research B 23(2), 83-102 (figura 1). Red de 4 paradas (A, X, Y, B) y 4 líneas:
    línea 1: A -> B 25 min                     intervalo 12 min
    línea 2: A -> X 7 min, X -> Y 6 min       intervalo 12 min
    línea 3: X -> Y 4 min, Y -> B 4 min       intervalo 30 min
    línea 4: Y -> B 10 min                     intervalo 6 min
Espera = mitad del intervalo combinado de las líneas elegidas. 1 000 viajes de A a B.
Solución conocida: tiempo esperado 27.75 min; línea 1: 500; línea 2: 500 (A-X y X-Y); línea 3: 0 en X-Y y 83.3 en Y-B;
línea 4: 416.7.

Se arma la red con las MISMAS piezas que construir_grafo() (nodos S de parada, R de línea; aristas subir, viajar, bajar)
y se resuelve con las dos versiones del proyecto: asignar_estrategias() de 02_grafo_pasajeros.py y _destinos() de
evaluador.py. Para que coincida con el ejemplo: sin penalización por subida, buses regulares (CV = 0), sin peso del tranvía.

Uso:  py verificacion/01_spiess_florian.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

OPT = Path(__file__).resolve().parents[1] / "optimizacion"
sys.path.insert(0, str(OPT))
gp = importlib.import_module("02_grafo_pasajeros")
ev = importlib.import_module("evaluador")

gp.PEN_SUBIDA = 0.0                        # el ejemplo no tiene penalización por subida
LINEAS = {"L1": (12, [("A", 0), ("B", 25)]),
          "L2": (12, [("A", 0), ("X", 7), ("Y", 13)]),
          "L3": (30, [("X", 0), ("Y", 4), ("B", 8)]),
          "L4": (6, [("Y", 0), ("B", 10)])}
ESPERADO = {"tiempo": 27.75, ("L1", 0): 500, ("L2", 0): 500, ("L2", 1): 500, ("L3", 0): 0, ("L3", 1): 83.33,
            ("L4", 0): 416.67}


def red():
    G = nx.DiGraph()
    for l, (h, paradas) in LINEAS.items():               # igual que construir_grafo() con cv = 0
        for i, (p, t) in enumerate(paradas):
            if i < len(paradas) - 1:
                e = h * (1 + 0 ** 2) / 2
                G.add_edge(("S", p), ("R", l, i), w=e + gp.PEN_SUBIDA, tipo="subir", id_ld=l, espera=e)
                G.add_edge(("R", l, i), ("R", l, i + 1), w=paradas[i + 1][1] - t, min_real=paradas[i + 1][1] - t,
                           tipo="viajar", id_ld=l, tramo=i)
            if i > 0:
                G.add_edge(("R", l, i), ("S", p), w=0.0, tipo="bajar", id_ld=l)
    G.add_edge(("O", "A"), ("S", "A"), w=0.0, tipo="acceso")
    G.add_edge(("S", "B"), ("D", "B"), w=0.0, tipo="salida")
    return G


def con_evaluador(G, od):
    """arma la estructura que usa evaluador.py (misma traducción que Evaluador.__init__) y llama a _destinos()."""
    nodos = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodos)}
    cod = {"viajar": ev.T_VIAJAR, "subir": ev.T_SUBIR, "acceso": ev.T_ACCESO, "salida": ev.T_ACCESO,
           "caminar": ev.T_CAMINAR}
    R = {"ini": [], "fin": [], "costo": [], "tipo": [], "real": [], "n_nodos": len(nodos), "origenes": None}
    frec, aristas = [], []
    for a, b, e in G.edges(data=True):
        R["ini"].append(idx[a]); R["fin"].append(idx[b]); R["tipo"].append(cod.get(e["tipo"], ev.T_OTRO))
        R["real"].append(float(e.get("min_real", e["w"])))
        R["costo"].append(gp.PEN_SUBIDA if e["tipo"] == "subir" else float(e["w"]))
        frec.append(1 / (2 * e["espera"]) if e["tipo"] == "subir" else ev.INF)
        aristas.append(e)
    R["entran"] = [[] for _ in nodos]
    for k, j in enumerate(R["fin"]):
        R["entran"][j].append(k)
    R["lotes"] = [(idx[("D", "B")], [(idx[("O", "A")], float(od.loc["A", "B"]))])]
    ev._iniciar(R)
    flujo, tot, por_origen = ev._destinos(([0], frec))
    carga = {}
    for k, v in enumerate(flujo):
        if aristas[k]["tipo"] == "viajar":
            carga[(aristas[k]["id_ld"], aristas[k]["tramo"])] = v
    q, qc = por_origen[idx[("O", "A")]]
    return carga, qc / q, tot


if __name__ == "__main__":
    G = red()
    od = pd.DataFrame([[0, 1000], [0, 0]], index=["A", "B"], columns=["A", "B"])
    carga1, sub1, tot1 = gp.asignar_estrategias(G, od)
    t1 = (tot1["espera"] + tot1["viaje"] + tot1["acceso"] + tot1["caminar"]) / tot1["viajes"]
    carga2, t2, tot2 = con_evaluador(G, od)

    filas = [{"medida": "tiempo esperado A-B (min)", "publicado": ESPERADO["tiempo"],
              "02_grafo_pasajeros": round(t1, 2), "evaluador": round(t2, 2)}]
    for (l, i), v in [(k, v) for k, v in ESPERADO.items() if k != "tiempo"]:
        tramo = "-".join(p for p, _ in LINEAS[l][1][i:i + 2])
        filas.append({"medida": f"pasajeros {l} {tramo}", "publicado": v,
                      "02_grafo_pasajeros": round(carga1.get((l, i), 0), 2), "evaluador": round(carga2.get((l, i), 0), 2)})
    t = pd.DataFrame(filas)
    t["coincide"] = ((t["02_grafo_pasajeros"] - t.publicado).abs() < 0.01 * t.publicado.clip(lower=1)) & \
                    ((t["evaluador"] - t.publicado).abs() < 0.01 * t.publicado.clip(lower=1))
    print(t.to_string(index=False))
    print("\nRESULTADO:", "APROBADA" if t.coincide.all() else "NO APROBADA")
    out = Path(__file__).resolve().parent / "resultados"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "01_spiess_florian.csv", index=False, encoding="utf-8-sig")
