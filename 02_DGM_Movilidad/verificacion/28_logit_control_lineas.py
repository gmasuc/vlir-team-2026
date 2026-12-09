"""
28_logit_control_lineas.py — Control de G52: ¿la elección con probabilidad daña el reparto entre líneas de bus?

Para θ = ∞ (todo o nada), 0.2, 0.1, 0.05 y 0.0123 (ρ = 1.5), con las mismas redes de 27_eleccion_logit.py:
  - estabilidad: orden (Spearman) de las subidas por línea de bus frente a la línea base G39;
  - validación G-V1 (misma métrica que 06_validacion.py): parte de cada línea en las subidas frente a la demanda diaria
    del Escenario 0 (líneas de >= 150 pas/h equivalentes): orden y % de líneas a menos del 25 %; con y sin el tranvía.

Uso:    py verificacion/28_logit_control_lineas.py
Salida: verificacion/resultados/28_logit_control_lineas.csv, 28_logit_subidas_por_linea.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
p27 = importlib.import_module("27_eleccion_logit")      # con su nombre real: los procesos auxiliares lo reimportan
evm = p27.evm
OUT = AQUI / "resultados"
THETAS = [p27.INF, 0.2, 0.1, 0.05, 0.0123]


def subidas_por_linea(ev_b, ev_t, fb, ft):
    s = {}
    for ev, fl in ((ev_b, fb), (ev_t, ft)):
        for k, (a, b, e) in enumerate(ev.G.edges(data=True)):
            if e["tipo"] == "subir" and fl[k] > 0:
                s[e["id_ld"]] = s.get(e["id_ld"], 0.0) + float(fl[k])
    return pd.Series(s)


def gv1(lin, sub, con_tranvia=True):
    """misma métrica que 06_validacion.parte_grafo (G-V1)."""
    lin = lin.copy()
    lin["subidas_h"] = lin.id_ld.map(sub).fillna(0)
    if not con_tranvia:
        lin = lin[lin.modo == "bus"]
    e0 = pd.read_csv(evm.gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod_%"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs_%"] = 100 * val.dem / val.dem.sum()
    val["pequena"] = val["obs_%"] / 100 * val.subidas_h.sum() < 150
    g = val[~val.pequena]
    ok = (100 * (g["mod_%"] - g["obs_%"]) / g["obs_%"]).abs() < 25
    return g["mod_%"].corr(g["obs_%"], method="spearman"), 100 * ok.mean(), len(g)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    base = evm.Evaluador(bus_kmh=17.8, theta=None)        # todo o nada (v1.0): referencia y red de partida
    r0 = base.evaluar()
    lin = base.lin
    base.cerrar()
    s0 = pd.Series(r0["subidas"])
    ev_b = p27.EvalRed(p27.red_sin_tranvia(base.G), base, procesos=5)
    ev_t = p27.EvalRed(p27.red_con_tranvia(base.G), base, procesos=5)
    cb, ct = ev_b.costos(), ev_t.costos()
    bus = lin.loc[lin.modo == "bus", "id_ld"]
    filas, cols = [], {"linea_base": s0}
    sp, pc, n = gv1(lin, s0)
    sp2, pc2, n2 = gv1(lin, s0, False)
    filas.append({"theta": "línea base", "estab_bus_vs_base": 1.0, "GV1_orden": round(sp, 3), "GV1_dentro25_%": round(pc),
                  "GV1_orden_solo_bus": round(sp2, 3), "GV1_dentro25_solo_bus_%": round(pc2), "n_lineas": n})
    print(filas[-1], flush=True)
    for th in THETAS:
        p = p27.probabilidades(cb, ct, th, 1.5)
        fb, _ = ev_b.asignar({od: 1.0 - p.get(od, 0.0) for od in cb})
        ft, _ = ev_t.asignar(p)
        s = subidas_por_linea(ev_b, ev_t, fb, ft)
        cols[f"theta_{th}"] = s
        estab = s.reindex(bus).fillna(0).corr(s0.reindex(bus).fillna(0), method="spearman")
        sp, pc, n = gv1(lin, s)
        sp2, pc2, n2 = gv1(lin, s, False)
        filas.append({"theta": th, "estab_bus_vs_base": round(estab, 3), "GV1_orden": round(sp, 3),
                      "GV1_dentro25_%": round(pc), "GV1_orden_solo_bus": round(sp2, 3),
                      "GV1_dentro25_solo_bus_%": round(pc2), "n_lineas": n})
        print(filas[-1], flush=True)
    ev_b.cerrar()
    ev_t.cerrar()
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "28_logit_control_lineas.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cols).round(1).to_csv(OUT / "28_logit_subidas_por_linea.csv", encoding="utf-8-sig")
    print(d.to_string(index=False))
