"""
Análisis de sensibilidad global del grafo de pasajeros con el método de Morris (efectos elementales).
Criterios de aceptación de la línea base, parte 9a (criterios_aceptacion_linea_base.md); pedido por Pedro el 01-12-2026.

Método (Morris 1991; Campolongo, Cariboni y Saltelli 2007): R trayectorias; en cada una se parte de un punto al azar de
una grilla de P niveles y se cambia un factor por vez en Δ = P / (2 (P - 1)) (en escala 0-1). El efecto elemental de un
factor es el cambio del resultado dividido por Δ. Se resume con μ* (media del valor absoluto: importancia) y σ
(desviación: no linealidad o interacción con otros factores). Los resultados se expresan en las unidades de cada
salida por recorrer TODO el rango del factor (μ* × 1), para leerlos directamente.

Factores y rangos: tabla FACTORES (cada uno con su decisión del registro). Salidas: parte del tranvía en las subidas,
puerta a puerta (min), subidas por viaje, orden del reparto entre líneas (Spearman, G-V1) y % de líneas grandes con
diferencia < 25 %.

Uso (desde 02_DGM_Movilidad):  py verificacion/14_morris_grafo.py [R] [v1|v2]   (R = trayectorias, por defecto 10)
           py verificacion/14_morris_grafo.py resumir [v1|v2]                    (solo recalcula μ* y σ de lo corrido)
v3 (por defecto, 03-12-2026): mismos factores y rangos que v2, sobre la línea base vigente (G39: G24 + G27 + límite
UDA G32 + subida obligada G36 + matrices por modo «Temprano» G38 + red SUMO S19). Los archivos de v2 se hicieron con la
línea base del 02-12 (G27 sin G32/G36/G38/S19); volver a correr «v2» hoy usaría la línea base vigente.
Versiones: v2 (por defecto, 02-12-2026, G29): pesos con los rangos de la literatura (caminata 1.5-2.0, espera
1.5-2.5) y un factor más, el límite del tráfico B2 (G21) aplicado en fracción 0-1. v1 (01-12-2026, G25): rangos
originales, sin B2; sus archivos no llevan sufijo de versión.
Se puede interrumpir: cada evaluación se guarda y al volver a lanzarlo continúa donde quedó. Corre 4 trayectorias
a la vez, cada una en un proceso con el evaluador sin procesos auxiliares (el grafo cambia en cada punto).
Salidas: verificacion/resultados/14_morris[_v2]_t*.csv (muestras), 14_morris[_v2]_resultados.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

from multiprocessing import Pool

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"
V1 = "v1" in sys.argv
# v4 (07-12-2026): mismos factores que v3 sobre la línea base v1.1 (elección logit G54); con la opción todo_o_nada
# se usan los archivos de v3 (línea base v1.0)
PRE = "14_morris" if V1 else ("14_morris_v2" if "v2" in sys.argv else
                              ("14_morris_v3" if evm.THETA_LOGIT is None else "14_morris_v4"))
MUESTRAS = OUT / f"{PRE}_muestras.csv"
RESULTADOS = OUT / f"{PRE}_resultados.csv"
P = 4                                    # niveles de la grilla
DELTA = P / (2 * (P - 1))
SEMILLA = 20261201

# nombre: (decisión del registro, valor actual, mínimo, máximo)
FACTORES = {
    "bus_kmh": ("G24", 17.8, 17.2, 20.0),
    "peso_tranvia": ("G6", 0.6, 0.6, 1.1),
    "pen_subida_min": ("G7", 5.0, 3.0, 10.0),
    "acceso_m": ("G9", 600, 400, 800),
    "caminar_kmh": ("G10", 4.5, 4.0, 5.0),
    "rodeo": ("G10", 1.3, 1.2, 1.4),
    "transbordo_m": ("G11", 300, 200, 400),
    "peso_caminar": ("D5", 1.0, 1.0, 2.0),
    "peso_espera": ("D5", 1.0, 1.0, 2.0),
    "cv_bus_factor": ("G5", 1.0, 0.5, 1.5),
    "reparto_sumo": ("G3", 1.0, 0.0, 1.0),
    "celda_m": ("G8", 500, 300, 1000),
}
if not V1:                                # v2 (G29, aprobada por Pedro el 02-12-2026)
    FACTORES["peso_caminar"] = ("G27", 1.5, 1.5, 2.0)
    FACTORES["peso_espera"] = ("G27", 1.5, 1.5, 2.5)
    FACTORES["b2_trafico"] = ("G21/G28", 0.0, 0.0, 1.0)
NOMBRES = list(FACTORES)
K = len(NOMBRES)


def trayectorias(r, rng):
    """R trayectorias de K + 1 puntos en [0, 1]^K (diseño de Morris)."""
    niveles = np.arange(P - P // 2) / (P - 1)            # puntos de partida que permiten subir Δ
    out = []
    for _ in range(r):
        x = rng.choice(niveles, K)
        signo = np.ones(K)
        # empezar arriba en la mitad de los factores (al azar) para no sesgar hacia abajo
        arriba = rng.random(K) < 0.5
        x[arriba] = x[arriba] + DELTA
        signo[arriba] = -1
        orden = rng.permutation(K)
        pts = [x.copy()]
        for j in orden:
            x = x.copy()
            x[j] += signo[j] * DELTA
            pts.append(x)
        out.append((pts, orden))
    return out


def a_valores(u):
    return {n: FACTORES[n][2] + u[i] * (FACTORES[n][3] - FACTORES[n][2]) for i, n in enumerate(NOMBRES)}


def evaluar(v):
    orig = {k: getattr(gp, k) for k in ("PEN_SUBIDA", "F_TRANVIA", "ACCESO_M", "CAMINAR_M_MIN", "RODEO", "TRANSBORDO_M",
                                        "CELDA")}
    orig_oferta, orig_fac = gp.cargar_oferta, gp.factores_sumo
    orig_b2 = gp.BUS_TRAFICO, gp.B2_MEZCLA
    if "b2_trafico" in v:
        gp.BUS_TRAFICO, gp.B2_MEZCLA = v["b2_trafico"] > 0, v["b2_trafico"]
    gp.PEN_SUBIDA, gp.F_TRANVIA, gp.ACCESO_M = v["pen_subida_min"], v["peso_tranvia"], v["acceso_m"]
    gp.CAMINAR_M_MIN, gp.RODEO, gp.TRANSBORDO_M = v["caminar_kmh"] * 1000 / 60, v["rodeo"], v["transbordo_m"]
    gp.CELDA = round(v["celda_m"])

    def oferta():
        lin, par = orig_oferta()
        bus = lin.modo == "bus"
        lin.loc[bus, "cv_intervalo"] = lin.loc[bus, "cv_intervalo"] * v["cv_bus_factor"]
        return lin, par

    def factores(par):                    # 0 = velocidad uniforme en la línea; 1 = reparto según SUMO (actual)
        return {k: 1 + v["reparto_sumo"] * (f - 1) for k, f in orig_fac(par).items()}

    gp.cargar_oferta, gp.factores_sumo = oferta, factores
    try:
        ev = evm.Evaluador(procesos=1, bus_kmh=v["bus_kmh"], peso_caminar=v["peso_caminar"], peso_espera=v["peso_espera"])
        r = ev.evaluar()
        ev.cerrar()
    finally:
        for k, x in orig.items():
            setattr(gp, k, x)
        gp.cargar_oferta, gp.factores_sumo = orig_oferta, orig_fac
        gp.BUS_TRAFICO, gp.B2_MEZCLA = orig_b2
    t = r["totales"]
    lin = ev.lin.copy()
    lin["subidas_h"] = lin.id_ld.map(r["subidas"]).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod"] = val.subidas_h / val.subidas_h.sum()
    val["obs"] = val.dem / val.dem.sum()
    g = val[val.obs * val.subidas_h.sum() >= 150]
    return {"tranvia_%": 100 * t["subidas_tranvia"] / t["subidas"],
            "puerta_min": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
            "subidas_por_viaje": t["subidas"] / t["viajes"],
            "spearman_lineas": g["mod"].corr(g["obs"], method="spearman"),
            "lineas_ok_%": 100 * ((g["mod"] - g["obs"]).abs() / g["obs"] < 0.25).mean()}


def resumir():
    m = leer_muestras()
    salidas = ["tranvia_%", "puerta_min", "subidas_por_viaje", "spearman_lineas", "lineas_ok_%"]
    efectos = {n: {s: [] for s in salidas} for n in NOMBRES}
    for _, g in m.groupby("trayectoria"):
        g = g.sort_values("paso").reset_index(drop=True)   # los archivos por trayectoria repiten el índice
        if len(g) < K + 1:
            continue
        for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            n = b.factor
            du = getattr(b, f"u_{n}") - getattr(a, f"u_{n}")
            for s in salidas:
                efectos[n][s].append((g.loc[b.Index, s] - g.loc[a.Index, s]) / du)
    filas = []
    for n in NOMBRES:
        dec, actual, lo, hi = FACTORES[n]
        f = {"factor": n, "decision": dec, "actual": actual, "rango": f"{lo}–{hi}", "efectos": len(efectos[n][salidas[0]])}
        for s in salidas:
            e = np.array(efectos[n][s])
            f[f"mu*_{s}"] = round(float(np.abs(e).mean()), 3) if len(e) else None
            f[f"sigma_{s}"] = round(float(e.std(ddof=1)), 3) if len(e) > 1 else None
        filas.append(f)
    d = pd.DataFrame(filas).sort_values("mu*_tranvia_%", ascending=False)
    d.to_csv(RESULTADOS, index=False, encoding="utf-8-sig")
    print(f"trayectorias completas: {m.groupby('trayectoria').size().eq(K + 1).sum()}")
    print(d[["factor", "decision", "rango", "mu*_tranvia_%", "sigma_tranvia_%", "mu*_puerta_min",
             "mu*_spearman_lineas"]].to_string(index=False))


def leer_muestras():
    """todas las evaluaciones guardadas (archivo común de la primera versión + uno por trayectoria)"""
    fs = [f for f in [MUESTRAS, *sorted(OUT.glob(f"{PRE}_t*.csv"))] if f.exists()]
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["trayectoria", "paso"])


def correr_trayectoria(args):
    """una trayectoria completa en este proceso (evaluador sin procesos auxiliares: el grafo cambia en cada punto)"""
    it, pts, orden, listos = args
    evm._sin_ahorro_de_energia()
    archivo = OUT / f"{PRE}_t{it:02d}.csv"
    for paso, u in enumerate(pts):
        if (it, paso) in listos:
            continue
        v = a_valores(u)
        res = evaluar(v)
        fila = {"trayectoria": it, "paso": paso, "factor": NOMBRES[orden[paso - 1]] if paso else "",
                **{f"u_{n}": u[i] for i, n in enumerate(NOMBRES)}, **v, **res}
        pd.DataFrame([fila]).to_csv(archivo, mode="a", header=not archivo.exists(), index=False)
        print(it, paso, fila["factor"], {k: round(x, 3) for k, x in res.items()}, flush=True)
    return it


if __name__ == "__main__":
    if "resumir" in sys.argv:
        resumir()
        sys.exit()
    # Windows manda el proceso (en segundo plano) a los núcleos de eficiencia si no se desactiva el ahorro de energía
    evm._sin_ahorro_de_energia()
    R = next((int(a) for a in sys.argv[1:] if a.isdigit()), 10)
    PARALELO = 5                          # trayectorias a la vez (cada una 0.5-1 GB de memoria; hay ~6 GB libres)
    hechas = leer_muestras()
    listos = set(zip(hechas.trayectoria, hechas.paso)) if len(hechas) else set()
    rng = np.random.default_rng(SEMILLA)
    tareas = [(it, pts, orden, listos) for it, (pts, orden) in enumerate(trayectorias(R, rng))]
    with Pool(PARALELO) as pool:
        for it in pool.imap_unordered(correr_trayectoria, tareas):
            print("trayectoria terminada:", it, flush=True)
    resumir()
