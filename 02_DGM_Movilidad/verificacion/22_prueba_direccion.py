"""
22_prueba_direccion.py — Prueba de dirección de la línea base (G45): ¿el grafo responde con el signo correcto, y de
forma estable, cuando cambia la oferta?

La validación del año base (parte 5) compara una foto. El modelo se usa para comparar cambios, así que hay que
comprobar que la RESPUESTA sea confiable: con cada cambio simple de la oferta, el signo esperado (por sentido común)
debe repetirse en todo el rango de los supuestos inciertos. No es optimización: son cambios fijos, elegidos antes.

Cambios (sobre los intervalos de la línea base):
  T1  tranvía 10 -> 8 min (el cambio real de octubre de 2025)      esperado: tranvía sube, puerta a puerta no sube
  T2  tranvía 10 -> 12 min                                         esperado: tranvía baja, puerta a puerta no baja
  P1  paralelas al tranvía (21, 100, 13B) con el doble de intervalo  esperado: paralelas bajan, tranvía sube
  P2  paralelas con la mitad del intervalo                          esperado: paralelas suben, tranvía baja
  B1  la línea con más pasajeros observados fuera del corredor (Escenario 0), mitad del intervalo
                                                                    esperado: esa línea sube, puerta a puerta no sube
  A1  todos los buses con 25 % más de intervalo                     esperado: tranvía sube, puerta a puerta sube
Variantes de los supuestos: la línea base, cada factor de Morris v3 en su extremo (uno a la vez), los pesos locales
(G43) y los dos puntos de Morris v3 con el tranvía más bajo (0.04 %) y más alto (6.7 %).
Salida: verificacion/resultados/22_prueba_direccion.csv (se puede interrumpir y continuar) y _resumen.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import glob
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("morris", AQUI / "14_morris_grafo.py")
mo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mo)
gp, evm = mo.gp, mo.evm
SUF = "" if evm.THETA_LOGIT is None else "_v11"        # v1.1 = elección logit (G54); todo_o_nada = v1.0
OUT = mo.OUT / f"22_prueba_direccion{SUF}.csv"
RESUMEN = mo.OUT / f"22_prueba_direccion{SUF}_resumen.csv"

BASE = {n: f[1] for n, f in mo.FACTORES.items()}
PARALELAS = ["21", "100", "13B"]


def variantes():
    v = {"linea_base": {}}
    for n, (_, actual, lo, hi) in mo.FACTORES.items():
        for x, et in ((lo, "min"), (hi, "max")):
            if not np.isclose(x, actual):
                v[f"{n}={et}"] = {n: x}
    v["pesos_locales"] = {"peso_tranvia": 1.0, "peso_caminar": 4.0, "peso_espera": 0.9}
    m = pd.concat(pd.read_csv(f) for f in glob.glob(str(mo.OUT / "14_morris_v3_t*.csv")))
    for nombre, i in (("morris_tranvia_min", m["tranvia_%"].values.argmin()),
                      ("morris_tranvia_max", m["tranvia_%"].values.argmax())):
        v[nombre] = {n: float(m.iloc[i][n]) for n in mo.NOMBRES}
    return v


def linea_b1():
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[(e0.tipo != "Alargue") & ~e0.linea.isin(PARALELAS) & (e0.linea != "4000")]
    return str(e0.sort_values("demanda_dia").linea.iloc[-1])


def cambios(ev, b1):
    lin = ev.lin
    ids = lambda mask: lin.loc[mask, "id_ld"].tolist()
    tram = ids(lin.modo == "tranvia")
    par = ids(lin.linea_esc0.astype(str).isin(PARALELAS))
    bl = ids(lin.linea_esc0.astype(str) == b1)
    bus = ids(lin.modo == "bus")
    i0 = ev.int0
    esc = lambda ks, f: {k: i0[k] * f for k in ks}
    grupos = {"tram": tram, "paralelas": par, "b1": bl}
    return grupos, {"base": {}, "T1": {k: 8.0 for k in tram}, "T2": {k: 12.0 for k in tram},
                    "P1": esc(par, 2.0), "P2": esc(par, 0.5), "B1": esc(bl, 0.5), "A1": esc(bus, 1.25)}


def preparar(v):
    """mismo armado que 14_morris_grafo.evaluar; devuelve el evaluador y una función para restaurar el módulo."""
    orig = {k: getattr(gp, k) for k in ("PEN_SUBIDA", "F_TRANVIA", "ACCESO_M", "CAMINAR_M_MIN", "RODEO",
                                        "TRANSBORDO_M", "CELDA")}
    orig_oferta, orig_fac, orig_b2 = gp.cargar_oferta, gp.factores_sumo, (gp.BUS_TRAFICO, gp.B2_MEZCLA)
    gp.BUS_TRAFICO, gp.B2_MEZCLA = v["b2_trafico"] > 0, v["b2_trafico"]
    gp.PEN_SUBIDA, gp.F_TRANVIA, gp.ACCESO_M = v["pen_subida_min"], v["peso_tranvia"], v["acceso_m"]
    gp.CAMINAR_M_MIN, gp.RODEO, gp.TRANSBORDO_M = v["caminar_kmh"] * 1000 / 60, v["rodeo"], v["transbordo_m"]
    gp.CELDA = round(v["celda_m"])

    def oferta():
        lin, par = orig_oferta()
        b = lin.modo == "bus"
        lin.loc[b, "cv_intervalo"] = lin.loc[b, "cv_intervalo"] * v["cv_bus_factor"]
        return lin, par

    def factores(par):
        return {k: 1 + v["reparto_sumo"] * (f - 1) for k, f in orig_fac(par).items()}

    gp.cargar_oferta, gp.factores_sumo = oferta, factores
    try:
        ev = evm.Evaluador(procesos=1, bus_kmh=v["bus_kmh"], peso_caminar=v["peso_caminar"],
                           peso_espera=v["peso_espera"])
    finally:
        for k, x in orig.items():
            setattr(gp, k, x)
        gp.cargar_oferta, gp.factores_sumo = orig_oferta, orig_fac
        gp.BUS_TRAFICO, gp.B2_MEZCLA = orig_b2
    return ev


def correr(item):
    nombre, cambio_v, b1, hechos = item
    evm._sin_ahorro_de_energia()
    v = {**BASE, **cambio_v}
    ev = preparar(v)
    grupos, esc = cambios(ev, b1)
    filas = []
    for c, inter in esc.items():
        if (nombre, c) in hechos:
            continue
        r = ev.evaluar(intervalos=inter)
        t, s = r["totales"], r["subidas"]
        fila = {"variante": nombre, "cambio": c, "subidas": t["subidas"], "tranvia_sub": t["subidas_tranvia"],
                "tranvia_%": 100 * t["subidas_tranvia"] / t["subidas"],
                "puerta_min": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
                "paralelas_sub": sum(s.get(k, 0) for k in grupos["paralelas"]),
                "b1_sub": sum(s.get(k, 0) for k in grupos["b1"])}
        pd.DataFrame([fila]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(nombre, c, {k: round(x, 2) for k, x in fila.items() if isinstance(x, float)}, flush=True)
    ev.cerrar()
    return nombre


# (cambio, indicador, signo esperado del cambio respecto de "base")
ESPERADO = [("T1", "tranvia_sub", +1), ("T1", "puerta_min", -1),
            ("T2", "tranvia_sub", -1), ("T2", "puerta_min", +1),
            ("P1", "paralelas_sub", -1), ("P1", "tranvia_sub", +1),
            ("P2", "paralelas_sub", +1), ("P2", "tranvia_sub", -1),
            ("B1", "b1_sub", +1), ("B1", "puerta_min", -1),
            ("A1", "tranvia_sub", +1), ("A1", "puerta_min", +1)]


def resumir():
    d = pd.read_csv(OUT).drop_duplicates(["variante", "cambio"], keep="last")
    base = d[d.cambio == "base"].set_index("variante")
    filas = []
    for c, ind, sg in ESPERADO:
        x = d[d.cambio == c].set_index("variante")
        dif = x[ind] - base.loc[x.index, ind]
        rel = 100 * dif / base.loc[x.index, ind]
        # "no sube" / "no baja": se acepta un cambio nulo (|Δ| < 0.01 %) en el puerta a puerta
        ok = (np.sign(dif) == sg) | ((ind == "puerta_min") & (rel.abs() < 0.01))
        lb = rel.get("linea_base", np.nan)
        filas.append({"cambio": c, "indicador": ind, "esperado": "sube" if sg > 0 else "baja",
                      "variantes": len(x), "signo_correcto": int(ok.sum()),
                      "linea_base_%": round(lb, 2), "min_%": round(rel.min(), 2), "max_%": round(rel.max(), 2),
                      "fallan": ", ".join(x.index[~ok])})
    r = pd.DataFrame(filas)
    r.to_csv(RESUMEN, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(r.to_string(index=False))
    # elasticidad de las subidas del tranvía al intervalo con el cambio real de 2025 (10 -> 8 min)
    t1 = d[d.cambio == "T1"].set_index("variante").tranvia_sub
    e = np.log(t1 / base.loc[t1.index, "tranvia_sub"]) / np.log(8 / 10)
    print("\nElasticidad de las subidas del tranvía al intervalo (10 -> 8 min): línea base %.2f; rango %.2f a %.2f"
          % (e.get("linea_base", np.nan), e.min(), e.max()))
    print("->", RESUMEN)


if __name__ == "__main__":
    if "resumir" in sys.argv:
        resumir()
        sys.exit()
    evm._sin_ahorro_de_energia()
    b1 = linea_b1()
    print("línea B1 (más pasajeros observados fuera del corredor):", b1, flush=True)
    hechos = set()
    if OUT.exists():
        h = pd.read_csv(OUT)
        hechos = set(zip(h.variante, h.cambio))
    tareas = [(n, c, b1, hechos) for n, c in variantes().items()
              if not all((n, k) in hechos for k in ("base", "T1", "T2", "P1", "P2", "B1", "A1"))]
    print(len(tareas), "variantes por correr", flush=True)
    with Pool(5) as pool:
        for n in pool.imap_unordered(correr, tareas):
            print("variante terminada:", n, flush=True)
    resumir()
