"""
31_logit_caminata.py — Prueba G58: elección logit entre caminos a pie dentro de la estrategia (Florian y Constantin 2012).

Sobre la línea base v1.1 (logit bus/tranvía θ 0.262), se reparte en cada nodo sin espera (celda de origen, parada al
bajar, transbordo a pie) entre todos los enlaces que acercan al destino, con p ∝ exp(-θ_lineas · costo extra); entre
líneas de una misma parada sigue el reparto por frecuencia. Registrada antes de ver resultados (registro G58).

Control: θ_lineas = 1000 debe dar casi lo mismo que la v1.1 (prueba de que el nuevo orden de carga es correcto).

Uso:    py verificacion/31_logit_caminata.py
Salida: verificacion/resultados/31_logit_caminata.csv, 31_subidas_por_linea.csv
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
OUT = AQUI / "resultados"
VARIANTES = [("línea base v1.1", None), ("control θ_lineas 1000", 1000.0), ("θ_lineas 0.262 (Yap)", 0.262),
             ("θ_lineas 0.143 (Anderson)", 0.143)]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    filas, cols, s0, bus = [], {}, None, None
    for nombre, th in VARIANTES:
        ev = evm.Evaluador(procesos=3, bus_kmh=17.8, theta_lineas=th)
        r = ev.evaluar()
        ev.cerrar()
        lin = ev.lin
        s = pd.Series(r["subidas"])
        if s0 is None:
            s0, bus = s, lin.loc[lin.modo == "bus", "id_ld"]
        cols[nombre] = s
        t = r["totales"]
        sp, pc, n = p28.gv1(lin, s)
        sp2, pc2, _ = p28.gv1(lin, s, False)
        filas.append({"variante": nombre, "theta_lineas": th, "GV1_orden": round(sp, 3), "GV1_dentro25_%": round(pc),
                      "GV1_orden_solo_bus": round(sp2, 3), "GV1_dentro25_solo_bus_%": round(pc2), "n_lineas": n,
                      "estab_bus_vs_base": round(s.reindex(bus).fillna(0).corr(s0.reindex(bus).fillna(0),
                                                                               method="spearman"), 3),
                      "tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
                      "subidas_por_viaje": round(t["subidas"] / t["viajes"], 3),
                      "viajes": round(t["viajes"]),
                      "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2)})
        print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "31_logit_caminata.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cols).round(1).to_csv(OUT / "31_subidas_por_linea.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(d.to_string(index=False))
