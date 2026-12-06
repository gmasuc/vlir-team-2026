"""
Optimización de las frecuencias de los buses en hora pico (paso 4 del README, primera parte: solo frecuencias).

Variables: intervalo de cada una de las 38 líneas de bus (el mismo en ida y retorno), de un conjunto discreto. El tranvía
           no cambia.
Objetivos (los tres se minimizan; NSGA-II, Deb et al. 2002), decisiones O3, O4 y O13 de registro_decisiones.md:
  1. pasajero: tiempo puerta a puerta medio (min) del evaluador rápido (evaluador.py, estrategias óptimas);
  2. tranvía: − subidas al tranvía por hora (más es mejor);
  3. líneas que cambian: número de líneas cuyo intervalo es distinto del de hoy (O13, aprobado el 19-11-2026).
  El indicador provisorio «exposición a la congestión» (O5) se quitó el 24-11-2026 porque no tenía fundamento. El
  efecto sobre el auto se revisa al final, verificando en SUMO las alternativas finalistas.
Restricciones (≤ 0):
  - flota: buses en circulación en hora pico (Σ 2 × tiempo de recorrido observado / intervalo, Escenario 0) ≤ los de hoy;
  - intervalo de cada línea: no más de MAX_PEOR (5 min) peor que hoy y no mayor a 30 min (o al de hoy, si ya es mayor);
    se cumple por construcción (valores permitidos por línea);
  - equidad: ninguna celda de 500 m empeora su costo generalizado medio en más de MAX_CELDA (5 min);
  - capacidad del tranvía (O12, 24-11-2026): la carga máxima por tramo y sentido no supera
    OCUPACION × 285 pasajeros por vehículo (52 sentados + 233 de pie, Escenario 0 de la DGM) × tranvías por hora
    del grafo (intervalo de 10 min → 6/h) = 0.7 × 285 × 6 ≈ 1 197 pasajeros/h por sentido.
Supuesto de velocidad del bus: con la opción «bus_trafico» se usa el supuesto B2 (G21) y la salida va a <nombre>_b2.
Escenario de velocidad del bus (G23, 30-11-2026): con la opción «busNN» (p. ej. bus20, bus18.5) todas las líneas de bus
se escalan para que su mediana sea NN km/h y la salida va a <nombre>_busNN. Sin ella: Escenario 0 (22.1 km/h).
La flota se compara con la de hoy con los mismos tiempos de recorrido: con un factor común la proporción no cambia.

Uso:  py optimizacion/05_optimizar_frecuencias.py [poblacion] [generaciones] [nombre] [continuar] [bus_trafico | busNN]
      p. ej. prueba: 16 6 prueba;  completa: 100 60 completa
      «continuar» retoma una corrida cortada desde su historial.csv (las generaciones previas se descuentan)
Salida: optimizacion/frecuencias/<nombre>/ (frente.csv, historial.csv, resumen.txt, frente.png)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
import time
from pathlib import Path

import os

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from evaluador import Evaluador  # noqa: E402

POB = int(sys.argv[1]) if len(sys.argv) > 1 else 16
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 6
NOMBRE = sys.argv[3] if len(sys.argv) > 3 else "prueba"
B2 = "bus_trafico" in sys.argv   # supuesto B2 de la velocidad del bus (lo lee 02_grafo_pasajeros al importarse)
BUS_KMH = next((float(a[3:]) for a in sys.argv[4:] if a.startswith("bus") and a[3:].replace(".", "").isdigit()), None)
OUT = AQUI / "frecuencias" / (NOMBRE + ("_b2" if B2 else "") + (f"_bus{BUS_KMH:g}" if BUS_KMH else ""))
OUT.mkdir(parents=True, exist_ok=True)
INTERVALOS = [5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 60]
MAX_PEOR, MAX_INT, MAX_CELDA = 5, 30, 5.0
CAP_VEH_TRANVIA, OCUPACION = 285, 0.7   # Escenario 0 (DGM): 52 + 233; ocupación práctica 0.7 (criterio, O12)


# en Windows los procesos del evaluador vuelven a importar este archivo: todo lo que corre va bajo __main__
if __name__ == "__main__":
    ev = Evaluador(bus_kmh=BUS_KMH)
    lin = ev.lin[ev.lin.modo == "bus"].copy()
    lineas = sorted(lin.linea.unique(), key=lambda x: (len(x), x))
    e0 = pd.read_csv(AQUI.parent / "datos" / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    info = lin.groupby("linea").agg(id_ld=("id_ld", list), h0=("intervalo_min", "first"), esc0=("linea_esc0", "first"))
    info = info.loc[lineas]
    info["tr_pico"] = info.esc0.map(e0.tr_pico)
    # valores permitidos por línea
    permitidos = []
    for l, x in info.iterrows():
        tope = max(MAX_INT, x.h0)
        v = [h for h in INTERVALOS if h <= min(x.h0 + MAX_PEOR, tope)]
        if x.h0 not in v:
            v = sorted(set(v) | {x.h0})
        permitidos.append(v)
    info["permitidos"] = permitidos
    FLOTA0 = float((2 * info.tr_pico / info.h0).sum())
    TRAMOS_TRANVIA = [k for k in ev.int0 if k.startswith("RUTA TRANVIA")]
    CAP_TRANVIA = OCUPACION * CAP_VEH_TRANVIA * 60 / max(ev.int0[k] for k in TRAMOS_TRANVIA)
    print(f"{len(lineas)} líneas; buses en circulación hoy: {FLOTA0:.0f}; capacidad del tranvía "
          f"{CAP_TRANVIA:.0f} pasajeros/h por sentido; velocidad del bus: supuesto {'B2' if B2 else 'actual'}"
          f"{f'; buses a {BUS_KMH:g} km/h (mediana, G23)' if BUS_KMH else ''}",
          flush=True)


    def intervalos_de(x):
        return {l: info.permitidos.iloc[i][int(x[i])] for i, l in enumerate(lineas)}


    def indicadores(h_linea):
        inter = {k: h for l, h in h_linea.items() for k in info.loc[l, "id_ld"]}
        r = ev.evaluar(intervalos=inter)
        flota = sum(2 * info.loc[l, "tr_pico"] / h for l, h in h_linea.items())
        carga_tranvia = max((v for (k, _), v in r["carga"].items() if k in TRAMOS_TRANVIA), default=0.0)
        cambian = int(sum(h != info.loc[l, "h0"] for l, h in h_linea.items()))
        return r, flota, carga_tranvia, cambian


    base, _, CARGA_TRAN0, _ = indicadores(dict(info.h0))
    COSTO0 = base["costo_celda"]
    PUERTA0 = base["indicadores"]["min_puerta_a_puerta"]
    TRAN0 = base["totales"]["subidas_tranvia"]
    print(f"hoy: puerta a puerta {PUERTA0} min, tranvía {TRAN0:.0f} subidas/h, carga máxima del tranvía "
          f"{CARGA_TRAN0:.0f} pasajeros/h", flush=True)
    historial = []


    class Frecuencias(Problem):
        def __init__(self):
            super().__init__(n_var=len(lineas), n_obj=3, n_ieq_constr=3, xl=0,
                             xu=np.array([len(p) - 1 for p in info.permitidos]), vtype=int)

        def _evaluate(self, X, out, *args, **kwargs):
            F, G = [], []
            for x in X:
                h = intervalos_de(x)
                r, flota, carga_tran, cambian = indicadores(h)
                t = r["totales"]
                puerta = (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"]
                peor = max((r["costo_celda"].get(c, np.inf) - c0 for c, c0 in COSTO0.items()), default=0)
                F.append([puerta, -t["subidas_tranvia"], cambian])
                G.append([flota - FLOTA0, peor - MAX_CELDA, carga_tran - CAP_TRANVIA])
                historial.append({"puerta_min": puerta, "subidas_tranvia": t["subidas_tranvia"],
                                  "lineas_que_cambian": cambian, "flota": flota, "peor_celda_min": peor,
                                  "carga_max_tranvia": carga_tran, **{f"L{l}": v for l, v in h.items()}})
            out["F"], out["G"] = np.array(F), np.array(G)


    class Avance(Callback):
        def notify(self, algorithm):
            F = algorithm.opt.get("F")
            print(f"generación {algorithm.n_gen}: {len(historial)} evaluaciones; mejor puerta a puerta "
                  f"{F[:, 0].min():.2f} min; más tranvía {-F[:, 1].min():.0f} subidas/h ({time.strftime('%H:%M')})",
                  flush=True)
            pd.DataFrame(historial).to_csv(OUT / "historial.csv", index=False)


    t0 = time.time()
    # la población inicial incluye la situación actual (para que el frente nunca sea peor que hoy)
    x0 = np.array([[p.index(h) for p, h in zip(info.permitidos, info.h0)]])
    muestra = np.vstack([x0, IntegerRandomSampling()(Frecuencias(), POB - 1).get("X")])
    if "continuar" in sys.argv[4:]:
        # retoma una corrida cortada: parte de las mejores alternativas de historial.csv (factibles y no dominadas
        # primero, luego las que menos violan las restricciones) y corre solo las generaciones que faltan
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        prev = pd.read_csv(OUT / "historial.csv")
        historial.extend(prev.to_dict("records"))
        X = np.array([[info.permitidos.iloc[i].index(v) for i, v in enumerate(fila)]
                      for fila in prev[[f"L{l}" for l in lineas]].to_numpy()])
        F = np.c_[prev.puerta_min, -prev.subidas_tranvia, prev.lineas_que_cambian]
        cv = (np.maximum(prev.flota - FLOTA0, 0) + np.maximum(prev.peor_celda_min - MAX_CELDA, 0)
              + np.maximum(prev.carga_max_tranvia - CAP_TRANVIA, 0))
        X, unicos = np.unique(X, axis=0, return_index=True)
        F, cv = F[unicos], cv.to_numpy()[unicos]
        fact = np.flatnonzero(cv <= 0)
        orden = [fact[i] for frente in NonDominatedSorting().do(F[fact]) for i in frente]
        orden += list(np.flatnonzero(cv > 0)[np.argsort(cv[cv > 0])])
        muestra = X[orden[:POB]]
        hechas = len(prev) // POB
        print(f"continúa: {len(prev)} evaluaciones previas ({hechas} generaciones), faltan {GEN - hechas}", flush=True)
        GEN -= hechas
    alg = NSGA2(pop_size=POB, sampling=muestra,
                crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                mutation=PM(eta=20, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
    res = minimize(Frecuencias(), alg, ("n_gen", GEN), seed=1, callback=Avance(), verbose=False)

    # ----------------------------------------------------------------------------- salidas
    filas = []
    for x, f, g in zip(np.atleast_2d(res.X), np.atleast_2d(res.F), np.atleast_2d(res.G)):
        h = intervalos_de(x)
        filas.append({"puerta_min": round(f[0], 2), "ahorro_min": round(PUERTA0 - f[0], 2),
                      "subidas_tranvia": round(-f[1]), "cambio_tranvia_%": round(100 * (-f[1] / TRAN0 - 1), 1),
                      "lineas_que_cambian": int(round(f[2])), "flota": round(g[0] + FLOTA0, 1),
                      "peor_celda_min": round(g[1] + MAX_CELDA, 2),
                      "carga_max_tranvia": round(g[2] + CAP_TRANVIA),
                      **{f"L{l}": h[l] for l in lineas}})
    fr = pd.DataFrame(filas).sort_values("puerta_min")
    fr.to_csv(OUT / "frente.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(historial).to_csv(OUT / "historial.csv", index=False)
    hoy = pd.DataFrame([{"linea": l, "intervalo_hoy": info.loc[l, "h0"], "tr_pico": info.loc[l, "tr_pico"]}
                        for l in lineas])
    hoy.to_csv(OUT / "lineas_hoy.csv", index=False, encoding="utf-8-sig")
    txt = (f"Población {POB}, generaciones {GEN}, evaluaciones {len(historial)}, {(time.time() - t0) / 60:.0f} min\n"
           f"Velocidad del bus: {'supuesto B2 (G21)' if B2 else 'supuesto actual (Escenario 0 repartido con SUMO)'}"
           f"{f'; escalada a mediana {BUS_KMH:g} km/h (G23, factor {ev.factor_bus:.3f})' if BUS_KMH else ''}\n"
           f"Hoy: puerta a puerta {PUERTA0} min; tranvía {TRAN0:.0f} subidas/h (carga máxima {CARGA_TRAN0:.0f} "
           f"pasajeros/h, capacidad {CAP_TRANVIA:.0f}); buses en circulación {FLOTA0:.0f}\n"
           f"Alternativas en el frente: {len(fr)}\n")
    (OUT / "resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(fr.iloc[:, :8].to_string(index=False))

    import matplotlib.pyplot as plt  # noqa: E402
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    h = pd.DataFrame(historial)
    ok = (h.flota <= FLOTA0 + 1e-6) & (h.peor_celda_min <= MAX_CELDA) & (h.carga_max_tranvia <= CAP_TRANVIA)
    for ax, (col, et, y0) in zip(axs, [("subidas_tranvia", "Subidas al tranvía por hora", TRAN0),
                                       ("lineas_que_cambian", "Líneas que cambian de intervalo", 0)]):
        ax.scatter(h[~ok].puerta_min, h[~ok][col], s=6, c="#ccc", label="no cumple restricciones")
        ax.scatter(h[ok].puerta_min, h[ok][col], s=8, c="#7fa7d1", label="cumple")
        ax.scatter(fr.puerta_min, fr[col], s=25, c="#c0392b", label="frente (no dominadas)")
        ax.scatter([PUERTA0], [y0], marker="*", s=200, c="k", label="hoy")
        ax.set_xlabel("Tiempo puerta a puerta medio (min)")
        ax.set_ylabel(et)
        ax.legend(fontsize=8)
    fig.suptitle(f"Optimización de frecuencias ({NOMBRE}): {len(historial)} alternativas evaluadas")
    fig.tight_layout()
    fig.savefig(OUT / "frente.png", dpi=130)
    ev.cerrar()
