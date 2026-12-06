"""
Reevalúa las finalistas en el grafo de pasajeros con la velocidad que SUMO dio a las líneas cuya frecuencia cambió
(aprobado por Pedro el 27-11-2026). El grafo supone que la velocidad de una línea no depende de su frecuencia; la
verificación en SUMO con tres semillas (09_resumen_finalistas_sumo.py) mostró que algunas líneas van más lentas
cuando se les sube mucho la frecuencia.

Regla para corregir una línea (fija antes de mirar el resultado del grafo):
  - su intervalo cambia en la alternativa, y
  - en las 3 semillas su velocidad en SUMO cambia en el mismo sentido frente a la base esc0 de la misma semilla, y
  - el cambio medio es de al menos 1 km/h.
Factor = velocidad media en la alternativa / velocidad media en esc0 (3 semillas). Se aplica a la velocidad observada
de la línea en el grafo (Escenario 0), en los dos sentidos.

Salida: optimizacion/frecuencias/finalistas/reevaluacion_velocidad_sumo.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/10_reevaluar_velocidad_sumo.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

gp = evm.gp
FIN = AQUI / "frecuencias" / "finalistas"
CARP = AQUI.parent / "simulacion_sumo" / "buses" / "calibrada_{}_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc{}"
SEMILLAS = ["", "_seed2", "_seed3"]
ALTS = ["altA", "altB", "altC", "altD"]


def vel_lineas(alt, suf):
    v = pd.read_csv(Path(str(CARP).format(alt, suf)) / "velocidad_lineas.csv", index_col=0, dtype={"linea": str})
    return v[(v.modo == "bus") & ~v.sospechosa].groupby("linea").kmh_sim.mean()


def factores(alt, hoy, h):
    base = pd.DataFrame({s: vel_lineas("esc0", s) for s in SEMILLAS})
    alt_v = pd.DataFrame({s: vel_lineas(alt, s) for s in SEMILLAS})
    fac, filas = {}, []
    for l in hoy.index[hoy != h]:
        if l not in base.index or l not in alt_v.index:
            continue
        d = alt_v.loc[l] - base.loc[l]
        aplica = bool(((d > 0).all() or (d < 0).all()) and abs(d.mean()) >= 1)
        f = alt_v.loc[l].mean() / base.loc[l].mean()
        filas.append({"alternativa": alt, "linea": l, "dif_media_kmh": round(d.mean(), 2),
                      "dif_min": round(d.min(), 2), "dif_max": round(d.max(), 2), "factor": round(f, 3),
                      "se_corrige": aplica})
        if aplica:
            fac[l] = f
    return fac, filas


class EvaluadorCorregido(evm.Evaluador):
    """Evaluador con la velocidad de algunas líneas multiplicada por un factor (en cargar_oferta)."""

    def __init__(self, fac):
        orig = gp.cargar_oferta

        def cargar():
            lin, par = orig()
            sel = lin.linea.isin(fac)
            lin.loc[sel, "kmh"] = lin.loc[sel, "kmh"] * lin.loc[sel, "linea"].map(fac)
            return lin, par

        gp.cargar_oferta = cargar
        try:
            super().__init__()
        finally:
            gp.cargar_oferta = orig


def indicadores(ev, h_linea):
    lin = ev.lin[ev.lin.modo == "bus"]
    ids = lin.groupby("linea").id_ld.agg(list)
    r = ev.evaluar(intervalos={k: float(h_linea[l]) for l in ids.index if l in h_linea for k in ids[l]})
    t = r["totales"]
    return (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"], t["subidas_tranvia"], r["costo_celda"]


if __name__ == "__main__":
    hoy = pd.read_csv(FIN / "esc0.csv", dtype={"linea": str}).set_index("linea").intervalo_min
    ev0 = evm.Evaluador()
    p0, s0, c0 = indicadores(ev0, hoy)
    filas, detalle = [], []
    for alt in ALTS:
        h = pd.read_csv(FIN / f"{alt}.csv", dtype={"linea": str}).set_index("linea").intervalo_min
        fac, det = factores(alt, hoy, h)
        detalle += det
        p_sin, s_sin, _ = indicadores(ev0, h)
        if fac:
            ev = EvaluadorCorregido(fac)
            p_con, s_con, c_con = indicadores(ev, h)
            ev.cerrar()
        else:
            p_con, s_con, c_con = p_sin, s_sin, None
        peor = max((c_con.get(c, float("inf")) - v for c, v in c0.items()), default=0) if c_con else None
        filas.append({"alternativa": alt, "lineas_corregidas": ", ".join(f"{l} (x{f:.2f})" for l, f in fac.items()) or "ninguna",
                      "ahorro_min_grafo": round(p0 - p_sin, 3), "ahorro_min_corregido": round(p0 - p_con, 3),
                      "tranvia_%_grafo": round(100 * (s_sin / s0 - 1), 1),
                      "tranvia_%_corregido": round(100 * (s_con / s0 - 1), 1),
                      "peor_celda_min_corregido": None if peor is None else round(peor, 2)})
        print(filas[-1], flush=True)
    ev0.cerrar()
    res = pd.DataFrame(filas)
    res.to_csv(FIN / "reevaluacion_velocidad_sumo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detalle).to_csv(FIN / "reevaluacion_lineas_revisadas.csv", index=False, encoding="utf-8-sig")
    print(f"hoy: puerta a puerta {p0:.2f} min, tranvía {s0:.0f} subidas/h")
    print(pd.DataFrame(detalle).to_string(index=False))
    print(res.to_string(index=False))
