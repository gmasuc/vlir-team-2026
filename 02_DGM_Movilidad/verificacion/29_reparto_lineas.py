"""
29_reparto_lineas.py — Pruebas G55 y G56 sobre el reparto entre líneas de bus (parte 5b, validación G-V1).

G55: la línea base v1.1 con las matrices de datosmov del día completo (la validación G-V1 usa demanda diaria).
G56: castigo por subida con el segundo pasaje (tarifa no integrada): 11.3 min (central: 3.8 de Yap et al. 2020 +
     USD 0.30 ÷ USD 2.40/h de Feijoo 2021) y 8.1 min (con lluvia: USD 4.20/h); hoy 5 min.
Las dos registradas antes de ver resultados (registro_decisiones.md, G55 y G56). Es solo prueba: no cambia la línea base.

Uso:    py verificacion/29_reparto_lineas.py
Salida: verificacion/resultados/29_reparto_lineas.csv, 29_subidas_por_linea.csv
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
VARIANTES = [                                   # (nombre, matriz del día, castigo por subida en min)
    ("línea base v1.1 (7-8 h, 5 min)", False, 5.0),
    ("G55: matriz del día", True, 5.0),
    ("G56: transbordo 11.3 min", False, 11.3),
    ("G56: transbordo 8.1 min", False, 8.1),
    ("G55+G56: día y 11.3 min", True, 11.3),
    ("G55+G56: día y 8.1 min", True, 8.1),
]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    od0, pen0 = gp.OD_MODO, gp.PEN_SUBIDA
    filas, cols, s0, bus = [], {}, None, None
    for nombre, dia, pen in VARIANTES:
        gp.OD_MODO = DIA if dia else od0
        gp.PEN_SUBIDA = pen
        ev = evm.Evaluador(procesos=2, bus_kmh=17.8)       # 2 por red: la prueba de dirección corre a la vez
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
        filas.append({"variante": nombre, "castigo_subida_min": pen, "matriz": "día" if dia else "7-8 h",
                      "GV1_orden": round(sp, 3), "GV1_dentro25_%": round(pc), "GV1_orden_solo_bus": round(sp2, 3),
                      "GV1_dentro25_solo_bus_%": round(pc2), "n_lineas": n,
                      "estab_bus_vs_base": round(s.reindex(bus).fillna(0).corr(s0.reindex(bus).fillna(0),
                                                                               method="spearman"), 3),
                      "tranvia_%": round(100 * t["subidas_tranvia"] / t["subidas"], 2),
                      "subidas_por_viaje": round(t["subidas"] / t["viajes"], 3),
                      "puerta_min": round((t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], 2)})
        print(filas[-1], flush=True)
    gp.OD_MODO, gp.PEN_SUBIDA = od0, pen0
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "29_reparto_lineas.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cols).round(1).to_csv(OUT / "29_subidas_por_linea.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(d.to_string(index=False))
