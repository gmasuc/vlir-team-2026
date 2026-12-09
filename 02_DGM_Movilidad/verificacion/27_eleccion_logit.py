"""
27_eleccion_logit.py — Prueba: elección con probabilidad entre «solo bus» y «con tranvía» (registro G52).

El grafo de la línea base asigna «todo o nada»: cada viaje toma la estrategia de menor costo generalizado, así que si el
tranvía cuesta un poco más que el bus no recibe a nadie. Aquí cada viaje se reparte entre dos alternativas con un logit
binario (elección de submodo):
    C_bus  = costo de la mejor estrategia sin tranvía (red sin las subidas al tranvía)
    C_tram = costo de la mejor estrategia que usa el tranvía al menos una vez (red en dos capas: se pasa de la capa 0
             a la 1 solo al subir al tranvía; el destino está en la capa 1)
    P(tranvía) = 1 / (1 + exp(θ · (C_tram − C_bus)))   si C_tram <= ρ · C_bus; si no, 0
Cada parte de la demanda se asigna con su propia estrategia (Spiess y Florian), como en la línea base.

θ central 0.0123 por minuto: coeficiente del tiempo de viaje del MNL local (Feijoo Criollo 2021, anexo I, modelo 1,
día sin lluvia). Sensibilidad 0.025, 0.05, 0.1, 0.2 e ∞ (todo o nada entre las dos alternativas). ρ = 1.5 y sin filtro.

Uso:    py verificacion/27_eleccion_logit.py
Salida: verificacion/resultados/27_eleccion_logit.csv (una fila por θ, ρ y escenario), 27_eleccion_logit_paradas.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # cada proceso con un solo hilo numérico (memoria)
import heapq
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "optimizacion"))
import evaluador as evm  # noqa: E402

OUT = AQUI / "resultados"
INF = float("inf")
THETAS = [INF, 0.2, 0.1, 0.05, 0.025, 0.0123]
RHOS = [1.5, INF]
if "literatura" in sys.argv:      # G53: θ de elección de ruta (Yap et al. 2020; Anderson 2013; Raveau 2012, Santiago)
    THETAS, RHOS = [0.262, 0.143, 0.095], [1.5]
TRAM = "RUTA TRANVIA"


# ---------------------------------------------------------------- redes
def red_sin_tranvia(G):
    H = G.copy()
    H.remove_edges_from([(a, b) for a, b, e in G.edges(data=True)
                         if e["tipo"] == "subir" and str(e.get("id_ld", "")).startswith(TRAM)])
    return H


def red_con_tranvia(G):
    """dos capas: 0 = todavía no subió al tranvía, 1 = ya subió. El origen está en la capa 0 y el destino en la 1."""
    def n0(n):
        return n if n[0] == "O" else (0, n)

    def n1(n):
        return n if n[0] == "D" else (1, n)
    H = nx.DiGraph()
    for a, b, e in G.edges(data=True):
        H.add_edge(n1(a), n1(b), **e)
        sube_tram = e["tipo"] == "subir" and str(e.get("id_ld", "")).startswith(TRAM)
        H.add_edge(n0(a), n1(b) if sube_tram else n0(b), **e)
    return H


def original(n):
    return n[1] if isinstance(n[0], int) else n


class EvalRed(evm.Evaluador):
    """el mismo evaluador, pero sobre una red ya armada (G) y la demanda de la línea base."""
    def __init__(self, G, base, procesos=None):
        self.lin, self.par, self.G, self.odc = base.lin, base.par, G, base.odc
        pc, pe = base.pesos["caminar"], base.pesos["espera"]
        gp = evm.gp
        nodos = list(G.nodes)
        idx = {n: i for i, n in enumerate(nodos)}
        ini, fin, costo, tipo, real, lin_k, tramo = [], [], [], [], [], [], []
        cod = {"viajar": evm.T_VIAJAR, "subir": evm.T_SUBIR, "acceso": evm.T_ACCESO, "salida": evm.T_ACCESO,
               "caminar": evm.T_CAMINAR}
        for a, b, e in G.edges(data=True):
            ini.append(idx[a]); fin.append(idx[b]); tipo.append(cod.get(e["tipo"], evm.T_OTRO))
            real.append(float(e.get("min_real", e["w"]))); lin_k.append(e.get("id_ld")); tramo.append(e.get("tramo"))
            peso = pc if e["tipo"] in ("acceso", "salida", "caminar") else 1.0
            costo.append(gp.PEN_SUBIDA if e["tipo"] == "subir" else peso * float(e["w"]))
        entran = [[] for _ in nodos]
        for k, j in enumerate(fin):
            entran[j].append(k)
        self.lin_k, self.tramo, self.tipo = lin_k, tramo, tipo
        self.subir = [k for k, t in enumerate(tipo) if t == evm.T_SUBIR]
        self.cv2, self.int0 = base.cv2, base.int0
        m = self.odc.values
        self.lotes = []
        for jd, d in enumerate(self.odc.columns):
            r = idx.get(("D", d))
            if r is None:
                continue
            col = m[:, jd]
            dem = [(idx[("O", o)], float(col[io])) for io, o in enumerate(self.odc.index)
                   if col[io] > 0 and o != d and ("O", o) in idx]
            if dem:
                self.lotes.append((r, dem))
        self.par_od = [[(nodos[o][1], nodos[r][1]) for o, _ in dem] for r, dem in self.lotes]
        self.intrazonal = float(np.trace(m))
        self.celda_de = {idx[("O", o)]: o for o in self.odc.index if ("O", o) in idx}
        self.red = {"ini": ini, "fin": fin, "costo": costo, "tipo": tipo, "real": real, "entran": entran,
                    "origenes": None, "n_nodos": len(nodos), "lotes": self.lotes, "peso_espera": pe}
        self.pesos = base.pesos
        self.procesos = procesos or base.procesos
        from multiprocessing import Pool
        self.pool = Pool(self.procesos, initializer=evm._iniciar, initargs=(self.red,))

    def costos(self, intervalos=None):
        """costo generalizado de la estrategia óptima de cada par (origen, destino): {(o, d): minutos}."""
        frec = self.frecuencias(intervalos)
        n = self.procesos * 3
        res = self.pool.map(_costos, [(list(range(i, len(self.lotes), n)), frec) for i in range(n)])
        c = {}
        for parte in res:
            for i, us in parte:
                for (o, d), u in zip(self.par_od[i], us):
                    c[(o, d)] = u
        return c

    def asignar(self, mult, intervalos=None):
        """asigna la demanda × mult[(o, d)] y devuelve el flujo por arista y los totales."""
        frec = self.frecuencias(intervalos)
        n = self.procesos * 3
        tareas = []
        for i in range(n):
            ids = list(range(i, len(self.lotes), n))
            tareas.append((ids, frec, [[mult.get(od, 0.0) for od in self.par_od[j]] for j in ids]))
        res = self.pool.map(_asignar, tareas)
        return np.sum([r[0] for r in res], axis=0), np.sum([r[1] for r in res], axis=0)


# ---------------------------------------------------------------- trabajo de cada proceso
def _costos(args):
    ids, frec = args
    R = evm._R
    ini, fin, costo, entran = R["ini"], R["fin"], R["costo"], R["entran"]
    n_nodos, n_ar, pe = R["n_nodos"], len(ini), R["peso_espera"]
    salida = []
    for i in ids:
        r, dem = R["lotes"][i]
        u = [INF] * n_nodos
        f = [0.0] * n_nodos
        hecho = bytearray(n_ar)
        u[r] = 0.0
        heap = [(costo[k], k) for k in entran[r]]
        heapq.heapify(heap)
        while heap:
            key, k = heapq.heappop(heap)
            if hecho[k]:
                continue
            j = fin[k]
            if key != u[j] + costo[k]:
                continue
            hecho[k] = 1
            a = ini[k]
            ua, fa, fi = u[a], frec[k], f[a]
            if ua < key or (ua == key and fa == INF):
                continue
            if fa == INF:
                u[a], f[a] = key, INF
            elif fi == INF:
                continue
            elif fi == 0.0:
                u[a], f[a] = pe * 0.5 / fa + key, fa
            else:
                u[a], f[a] = (fi * ua + fa * key) / (fi + fa), fi + fa
            for k2 in entran[a]:
                if not hecho[k2]:
                    heapq.heappush(heap, (u[a] + costo[k2], k2))
        salida.append((i, [u[o] for o, _ in dem]))
    return salida


def _asignar(args):
    ids, frec, mults = args
    R = evm._R
    orig = R["lotes"]
    R["lotes"] = {i: (orig[i][0], [(o, q * m) for (o, q), m in zip(orig[i][1], mults[j])]) for j, i in enumerate(ids)}
    try:
        fl, tot, _ = evm._destinos((ids, frec))
    finally:
        R["lotes"] = orig
    return fl, tot


# ---------------------------------------------------------------- prueba
def probabilidades(cb, ct, theta, rho):
    p = {}
    for od, b in cb.items():
        t = ct.get(od, INF)
        if t == INF:
            continue
        if b == INF:
            p[od] = 1.0
        elif t > rho * b:
            continue
        elif theta == INF:
            p[od] = 1.0 if t < b else 0.0
        else:
            x = theta * (t - b)
            p[od] = 1.0 / (1.0 + math.exp(min(x, 700)))
    return p


def resumen(ev_b, ev_t, fb, tb, ft, tt):
    sub = sub_tr = 0.0
    paradas = {}
    for ev, fl in ((ev_b, fb), (ev_t, ft)):
        for k, (a, b, e) in enumerate(ev.G.edges(data=True)):
            v = float(fl[k])
            if v <= 0:
                continue
            es_tr = str(e.get("id_ld", "")).startswith(TRAM)
            if e["tipo"] == "subir":
                sub += v
                if es_tr:
                    sub_tr += v
                    p = original(a)[1]
                    paradas[p] = paradas.get(p, 0.0) + v
            elif e["tipo"] == "bajar" and es_tr:
                p = original(b)[1]
                paradas[p] = paradas.get(p, 0.0) + v
    tot = tb + tt
    puerta = (tot[1] + tot[2] + tot[3] + tot[4]) / tot[0]
    return {"subidas": sub, "tranvia_sub": sub_tr, "tranvia_%": 100 * sub_tr / sub, "puerta_min": puerta,
            "sin_camino": tot[5]}, paradas


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    evm._sin_ahorro_de_energia()
    base = evm.Evaluador(bus_kmh=17.8, theta=None)        # todo o nada (v1.0): referencia y red de partida
    r0 = base.evaluar()
    t0 = r0["totales"]
    print(f"línea base (todo o nada, estrategia completa): tranvía {100 * t0['subidas_tranvia'] / t0['subidas']:.2f} %",
          flush=True)
    tram_ids = [k for k in base.int0 if k.startswith(TRAM)]
    escenarios = {"actual": None, "tranvia_8min": {k: 8.0 for k in tram_ids}}
    base.cerrar()                                   # antes de abrir los otros dos grupos de procesos (memoria)
    ev_b = EvalRed(red_sin_tranvia(base.G), base, procesos=5)
    ev_t = EvalRed(red_con_tranvia(base.G), base, procesos=5)
    cz = pd.read_csv(OUT / "26_cazorla_demanda_estaciones.csv")
    import importlib.util
    spec = importlib.util.spec_from_file_location("p26", AQUI / "26_paradas_tranvia.py")
    p26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p26)
    sp = pd.read_csv(AQUI.parent / "optimizacion" / "subidas_por_parada" / "subidas_por_parada.csv", dtype={"parada": str})
    nom = sp[sp.modo == "tranvía"].set_index("parada").nombre.replace(p26.ALIAS).map(p26.norm)
    obs = cz.set_index(cz.estacion.map(p26.norm))["2023"]

    filas, paradas_out = [], []
    for esc, inter in escenarios.items():
        cb, ct = ev_b.costos(inter), ev_t.costos(inter)
        print(f"{esc}: costos listos ({len(cb)} pares)", flush=True)
        for rho in RHOS:
            for theta in THETAS:
                p = probabilidades(cb, ct, theta, rho)
                fb, tb = ev_b.asignar({od: 1.0 - p.get(od, 0.0) for od in cb}, inter)
                ft, tt = ev_t.asignar(p, inter)
                res, par = resumen(ev_b, ev_t, fb, tb, ft, tt)
                s = pd.Series(par).reindex(nom.index).fillna(0)
                rho_par = spearmanr(s.values, nom.map(obs).values).statistic
                fila = {"escenario": esc, "theta": theta, "rho": rho, **{k: round(v, 3) for k, v in res.items()},
                        "orden_paradas_tranvia_vs_cazorla": round(rho_par, 3)}
                filas.append(fila)
                print(fila, flush=True)
                if esc == "actual":
                    paradas_out.append(pd.DataFrame({"theta": theta, "rho": rho, "parada": s.index, "mov_h": s.values}))
    ev_b.cerrar()
    ev_t.cerrar()
    d = pd.DataFrame(filas)
    a = d[d.escenario == "actual"].set_index(["theta", "rho"])
    b = d[d.escenario == "tranvia_8min"].set_index(["theta", "rho"])
    a["respuesta_8min_%"] = (100 * (b.tranvia_sub / a.tranvia_sub - 1)).round(1)
    a["elasticidad_intervalo"] = (np.log(b.tranvia_sub / a.tranvia_sub) / -np.log(8 / 10)).round(2)
    a = a.reset_index()
    suf = "_literatura" if "literatura" in sys.argv else ""
    a.to_csv(OUT / f"27_eleccion_logit{suf}.csv", index=False, encoding="utf-8-sig")
    pd.concat(paradas_out).to_csv(OUT / f"27_eleccion_logit_paradas{suf}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(a.drop(columns=["escenario"]).to_string(index=False))
