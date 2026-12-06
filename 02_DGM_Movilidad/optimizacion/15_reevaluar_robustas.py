"""
Reevalúa las finalistas robustas (altA, altE, altF; O19) en el grafo con la velocidad que les dio SUMO y con los tres
escenarios de velocidad del bus (G23). Misma regla que O18 (10_reevaluar_velocidad_sumo.py), fijada antes de ver los
resultados: se corrige una línea si su intervalo cambia, su velocidad en SUMO cambia en el mismo sentido en las 3
semillas y el cambio medio es de 1 km/h o más; factor = velocidad media con la alternativa / con la base esc0.
El factor de la línea se aplica encima del escalado común de la velocidad del bus.

Salida: optimizacion/frecuencias/finalistas/reevaluacion_robustas.csv
Uso (desde 02_DGM_Movilidad): py optimizacion/15_reevaluar_robustas.py
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluador as evm  # noqa: E402

spec = importlib.util.spec_from_file_location("reev", AQUI / "10_reevaluar_velocidad_sumo.py")
reev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reev)
gp = evm.gp
FIN = AQUI / "frecuencias" / "finalistas"
ALTS = ["altA", "altE", "altF"]
VELOCIDADES = {"22.1": None, "20": 20.0, "18.5": 18.5}


class EvaluadorVel(evm.Evaluador):
    """Velocidad común del bus escalada a una mediana (G23) y, encima, factores por línea (O18)."""

    def __init__(self, kmh, fac):
        orig = gp.cargar_oferta

        def cargar():
            lin, par = orig()
            bus = lin.modo == "bus"
            f = kmh / lin.loc[bus].drop_duplicates("linea").kmh.median() if kmh else 1.0
            lin.loc[bus, "kmh"] = lin.loc[bus, "kmh"] * f
            sel = lin.linea.isin(fac)
            lin.loc[sel, "kmh"] = lin.loc[sel, "kmh"] * lin.loc[sel, "linea"].map(fac)
            return lin, par

        gp.cargar_oferta = cargar
        try:
            super().__init__()
        finally:
            gp.cargar_oferta = orig


if __name__ == "__main__":
    hoy = pd.read_csv(FIN / "esc0.csv", dtype={"linea": str}).set_index("linea").intervalo_min
    hs = {a: pd.read_csv(FIN / f"{a}.csv", dtype={"linea": str}).set_index("linea").intervalo_min for a in ALTS}
    facs, detalle = {}, []
    for a in ALTS:
        facs[a], det = reev.factores(a, hoy, hs[a])
        detalle += det
    print(pd.DataFrame(detalle).to_string(index=False), flush=True)
    filas = []
    for vel, kmh in VELOCIDADES.items():
        ev0 = EvaluadorVel(kmh, {})
        p0, s0, c0 = reev.indicadores(ev0, hoy)
        sin = {a: reev.indicadores(ev0, hs[a]) for a in ALTS}
        ev0.cerrar()
        for a in ALTS:
            if facs[a]:
                ev = EvaluadorVel(kmh, facs[a])
                p, s, c = reev.indicadores(ev, hs[a])
                ev.cerrar()
            else:
                p, s, c = sin[a]
            peor = max((c.get(k, float("inf")) - v for k, v in c0.items()), default=0)
            filas.append({"velocidad_bus": vel, "alternativa": a,
                          "lineas_corregidas": ", ".join(f"{l} (x{f:.2f})" for l, f in facs[a].items()) or "ninguna",
                          "ahorro_min_grafo": round(p0 - sin[a][0], 3), "ahorro_min_corregido": round(p0 - p, 3),
                          "tranvia_mas_h_grafo": round(sin[a][1] - s0), "tranvia_mas_h_corregido": round(s - s0),
                          "tranvia_%_corregido": round(100 * (s / s0 - 1), 1), "peor_celda_min_corregido": round(peor, 2)})
            print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(FIN / "reevaluacion_robustas.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
