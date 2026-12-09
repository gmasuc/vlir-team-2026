"""
Evaluador rápido de la oferta de transporte público: la asignación por estrategias óptimas de 02_grafo_pasajeros.py,
reescrita para que el optimizador pueda llamarla miles de veces.

Diferencias con asignar_estrategias() (mismo método y mismos resultados):
  - la red se prepara una sola vez (listas de Python, no el grafo de networkx); para probar otra oferta solo cambia la
    frecuencia de las aristas de subida (evaluar(intervalos=...));
  - el bucle interno usa listas y variables locales (sin numpy elemento por elemento, que es lento en Python);
  - los destinos se reparten entre los núcleos del procesador (multiprocessing), porque cada destino es independiente.

Desde la línea base v1.1 (07-12-2026, registro G54, aprobada por Pedro) cada viaje se reparte entre «solo bus» y «con
tranvía» con un logit binario (θ = 0.262 por minuto generalizado, Yap, Cats y van Arem 2020; ρ = 1.5): ver
_RedAsignacion y Evaluador.evaluar. La opción `todo_o_nada` (o Evaluador(theta=None)) reproduce la v1.0. En modo logit
no hay una sola red: los programas que leen el flujo arista por arista deben usar Evaluador.flujos(), que devuelve las
dos redes con su flujo; ev.pool y ev.lotes quedan en None (los diagnósticos antiguos de la v1.0 se corren con
`todo_o_nada`).

Uso como módulo:
    ev = Evaluador()                          # arma el grafo de la situación actual (una vez, ~5 s)
    r = ev.evaluar()                          # situación actual
    r = ev.evaluar(intervalos={"7|Ida": 6.0})  # otra oferta: {id_ld: minutos}
    ev.cerrar()
Uso como script (prueba de velocidad y comparación con 02_grafo_pasajeros.py):
    py optimizacion/evaluador.py [procesos]
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import heapq
import math
import importlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
gp = importlib.import_module("02_grafo_pasajeros")
INF = float("inf")
T_VIAJAR, T_SUBIR, T_ACCESO, T_CAMINAR, T_OTRO = 0, 1, 2, 3, 4
_R = None                                      # red de cada proceso (multiprocessing)


def _sin_ahorro_de_energia():
    """Windows 11 manda los procesos en segundo plano a los núcleos de eficiencia y a menor frecuencia («EcoQoS»):
    la misma evaluación tardaba de 3 a 40 s. Se desactiva para este proceso y se sube su prioridad."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class Estado(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    k32 = ctypes.windll.kernel32
    yo = k32.GetCurrentProcess()
    e = Estado(1, 1, 0)                        # PROCESS_POWER_THROTTLING_EXECUTION_SPEED: control sí, estado no
    k32.SetProcessInformation(yo, 4, ctypes.byref(e), ctypes.sizeof(e))     # 4 = ProcessPowerThrottling
    k32.SetPriorityClass(yo, 0x8000)           # ABOVE_NORMAL_PRIORITY_CLASS
    k32.SetThreadExecutionState(0x80000000 | 0x00000001)                    # no suspender mientras calcula


def _iniciar(red):
    global _R
    _R = red
    _sin_ahorro_de_energia()


def _destinos(args):
    """estrategias óptimas hacia cada destino del lote; acumula cargas por arista y totales."""
    if _R.get("theta_lineas"):
        return _destinos_logit(args)
    ids, frec = args
    R = _R
    lote = [R["lotes"][i] for i in ids]
    ini, fin, costo, tipo, real, entran, origenes = R["ini"], R["fin"], R["costo"], R["tipo"], R["real"], R["entran"], R["origenes"]
    n_nodos, n_ar = R["n_nodos"], len(ini)
    flujo = [0.0] * n_ar
    tot = [0.0] * 6
    por_origen = {}                            # nodo de origen -> [viajes, viajes × costo generalizado]                            # viajes, acceso, espera, viaje, caminar, sin_camino
    hpush, hpop = heapq.heappush, heapq.heappop
    for r, demanda in lote:                    # demanda = [(nodo_origen, viajes), ...]
        u = [INF] * n_nodos
        f = [0.0] * n_nodos
        sel = [-1] * n_nodos
        hecho = bytearray(n_ar)
        u[r] = 0.0
        heap = [(costo[k], k) for k in entran[r]]
        heapq.heapify(heap)
        orden = []
        while heap:
            key, k = hpop(heap)
            if hecho[k]:
                continue
            j = fin[k]
            if key != u[j] + costo[k]:
                continue
            hecho[k] = 1
            i = ini[k]
            ui = u[i]
            fa = frec[k]
            # empate de una arista sin espera (caminar, bajar, viajar): se mantiene la elegida antes. Cambiarla después
            # de que entró flujo al nodo dejaba pasajeros sin repartir (verificacion/02_consistencia_grafo.py, 11-11-2026)
            if ui < key or (ui == key and fa == INF):
                continue
            fi = f[i]
            if fa == INF:
                u[i] = key
                f[i] = INF
                sel[i] = k
            elif fi == INF:
                continue
            elif fi == 0.0:
                u[i] = R["peso_espera"] * 0.5 / fa + key   # la fórmula de combinación de abajo conserva el peso
                f[i] = fa
            else:
                u[i] = (fi * ui + fa * key) / (fi + fa)
                f[i] = fi + fa
            orden.append(k)
            ui = u[i]
            for k2 in entran[i]:
                if not hecho[k2]:
                    hpush(heap, (ui + costo[k2], k2))
        V = [0.0] * n_nodos
        for o, q in demanda:
            if u[o] == INF:
                tot[5] += q
            else:
                V[o] += q
                tot[0] += q
                a = por_origen.setdefault(o, [0.0, 0.0])
                a[0] += q
                a[1] += q * u[o]
        espera_nodos = set()
        for k in reversed(orden):
            i = ini[k]
            Vi = V[i]
            if Vi <= 0.0:
                continue
            fa = frec[k]
            if fa == INF:
                if sel[i] != k:
                    continue
                v = Vi
            else:
                fi = f[i]
                if fi == INF:
                    continue
                v = Vi * fa / fi
                espera_nodos.add(i)
            V[fin[k]] += v
            flujo[k] += v
            t = tipo[k]
            if t == T_VIAJAR:
                tot[3] += v * real[k]
            elif t == T_ACCESO:                    # minutos reales (sin el peso de la caminata)
                tot[1] += v * real[k]
            elif t == T_CAMINAR:
                tot[4] += v * real[k]
        for i in espera_nodos:
            tot[2] += V[i] * 0.5 / f[i]
    return flujo, tot, por_origen


def _destinos_logit(args):
    """_destinos con elección logit entre caminos a pie «eficientes» (G58, Florian y Constantin 2012, sección 4): en cada
    nodo sin espera (celda de origen, parada al bajar, transbordo a pie) los viajes se reparten entre todos los enlaces que
    acercan al destino (u_j < u_i) con p_k ∝ exp(-θ (c_k + u_j - u_i)); entre las líneas de una parada, por frecuencia."""
    ids, frec = args
    R = _R
    th = R["theta_lineas"]
    lote = [R["lotes"][i] for i in ids]
    ini, fin, costo, tipo, real, entran = R["ini"], R["fin"], R["costo"], R["tipo"], R["real"], R["entran"]
    n_nodos, n_ar = R["n_nodos"], len(ini)
    flujo = [0.0] * n_ar
    tot = [0.0] * 6
    por_origen = {}
    hpush, hpop = heapq.heappush, heapq.heappop
    exp = math.exp
    for r, demanda in lote:
        u = [INF] * n_nodos
        f = [0.0] * n_nodos
        sel = [-1] * n_nodos
        fidx = [0] * n_nodos
        att = {}                                # nodo con espera -> líneas atractivas
        cand = {}                               # nodo sin espera -> enlaces a pie revisados
        hecho = bytearray(n_ar)
        u[r] = 0.0
        heap = [(costo[k], k) for k in entran[r]]
        heapq.heapify(heap)
        paso = 0
        while heap:
            key, k = hpop(heap)
            if hecho[k]:
                continue
            j = fin[k]
            if key != u[j] + costo[k]:
                continue
            hecho[k] = 1
            i = ini[k]
            ui = u[i]
            fa = frec[k]
            if fa == INF:
                cand.setdefault(i, []).append(k)
            if ui < key or (ui == key and fa == INF):
                continue
            fi = f[i]
            if fa == INF:
                u[i] = key
                f[i] = INF
                sel[i] = k
            elif fi == INF:
                continue
            elif fi == 0.0:
                u[i] = R["peso_espera"] * 0.5 / fa + key
                f[i] = fa
                att.setdefault(i, []).append(k)
            else:
                u[i] = (fi * ui + fa * key) / (fi + fa)
                f[i] = fi + fa
                att.setdefault(i, []).append(k)
            paso += 1
            fidx[i] = paso
            ui = u[i]
            for k2 in entran[i]:
                if not hecho[k2]:
                    hpush(heap, (ui + costo[k2], k2))
        V = [0.0] * n_nodos
        for o, q in demanda:
            if u[o] == INF:
                tot[5] += q
            else:
                V[o] += q
                tot[0] += q
                a = por_origen.setdefault(o, [0.0, 0.0])
                a[0] += q
                a[1] += q * u[o]
        # carga de mayor a menor etiqueta (empates: el nodo etiquetado después va primero); los enlaces eficientes
        # (u_j < u_i) y los elegidos (u_j <= u_i) respetan ese orden
        nodos = sorted((i for i in range(n_nodos) if u[i] < INF and fidx[i] > 0), key=lambda i: (u[i], fidx[i]),
                       reverse=True)
        for i in nodos:
            Vi = V[i]
            if Vi <= 0.0:
                continue
            fi = f[i]
            if fi == INF:
                ui = u[i]
                ks = [k for k in cand.get(i, ()) if k == sel[i] or u[fin[k]] < ui - 1e-9]
                if len(ks) == 1:
                    reparto = [(ks[0], Vi)]
                else:
                    w = [exp(-th * (u[fin[k]] + costo[k] - ui)) for k in ks]
                    sw = sum(w)
                    reparto = [(k, Vi * x / sw) for k, x in zip(ks, w)]
            else:
                reparto = [(k, Vi * frec[k] / fi) for k in att.get(i, ())]
                tot[2] += Vi * 0.5 / fi
            for k, v in reparto:
                V[fin[k]] += v
                flujo[k] += v
                t = tipo[k]
                if t == T_VIAJAR:
                    tot[3] += v * real[k]
                elif t == T_ACCESO:
                    tot[1] += v * real[k]
                elif t == T_CAMINAR:
                    tot[4] += v * real[k]
    return flujo, tot, por_origen


FORZAR_SUBIDA = "permitir_a_pie" not in sys.argv     # G36 (02-12-2026): todo viaje sube al menos a un vehículo


def _forzar_subida(G):
    """
    La demanda son viajes hechos en bus o tranvía (datosmov), así que ninguno puede llegar solo caminando. Se divide cada
    parada en dos capas: ("S", p) antes de subir y ("SB", p) después de bajar de un vehículo. Se llega a pie a la capa
    «antes»; solo desde la capa «después» se sale caminando al destino. Se puede volver a subir (transbordo) desde las
    dos capas y caminar entre paradas dentro de cada capa.
    """
    import networkx as nx
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for a, b, e in G.edges(data=True):
        t = e["tipo"]
        if t == "salida":
            H.add_edge(("SB", a[1]), b, **e)
        elif t == "subir":
            H.add_edge(a, b, **e)
            H.add_edge(("SB", a[1]), b, **e)
        elif t == "bajar":
            H.add_edge(a, ("SB", b[1]), **e)
        elif t == "caminar":
            H.add_edge(a, b, **e)
            H.add_edge(("SB", a[1]), ("SB", b[1]), **e)
        else:
            H.add_edge(a, b, **e)
    return H


THETA_LOGIT = None if "todo_o_nada" in sys.argv else 0.262   # G54: θ por minuto generalizado (Yap et al. 2020)
RHO_LOGIT = 1.5                                               # G52: el tranvía solo se considera si cuesta <= 1.5 × bus
TRAM = "RUTA TRANVIA"


def red_sin_tranvia(G):
    """la misma red sin las subidas al tranvía (alternativa «solo bus»)."""
    H = G.copy()
    H.remove_edges_from([(a, b) for a, b, e in G.edges(data=True)
                         if e["tipo"] == "subir" and str(e.get("id_ld", "")).startswith(TRAM)])
    return H


def red_con_tranvia(G):
    """alternativa «con tranvía»: dos capas (0 = todavía no subió al tranvía, 1 = ya subió); se pasa de la 0 a la 1
    solo al subir al tranvía; el origen está en la capa 0 y el destino en la 1."""
    import networkx as nx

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


def nodo_original(n):
    """nombre del nodo en la red de una capa: (capa, nodo) -> nodo."""
    return n[1] if isinstance(n[0], int) else n


def probabilidades(cb, ct, theta, rho=RHO_LOGIT):
    """P(con tranvía) por par (origen, destino) con el logit binario de G52."""
    import math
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
            p[od] = 1.0 / (1.0 + math.exp(min(theta * (t - b), 700.0)))
    return p


def _costos(args):
    """solo la etapa de etiquetas de _destinos: costo de la estrategia óptima de cada origen hacia cada destino."""
    ids, frec = args
    R = _R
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
    """_destinos con la demanda de cada par multiplicada por su parte (mult)."""
    ids, frec, mults = args
    R = _R
    orig = R["lotes"]
    if mults is not None:
        R["lotes"] = {i: (orig[i][0], [(o, q * m) for (o, q), m in zip(orig[i][1], mults[j])])
                      for j, i in enumerate(ids)}
    try:
        return _destinos((ids, frec))
    finally:
        R["lotes"] = orig


class _RedAsignacion:
    """una red preparada para el cálculo rápido (listas de Python) con su propio grupo de procesos."""
    def __init__(self, G, odc, peso_caminar, peso_espera, procesos, cv2, int0, theta_lineas=None):
        self.G = G
        nodos = list(G.nodes)
        idx = {n: i for i, n in enumerate(nodos)}
        ini, fin, costo, tipo, real, lin_k, tramo, espera = [], [], [], [], [], [], [], []
        cod = {"viajar": T_VIAJAR, "subir": T_SUBIR, "acceso": T_ACCESO, "salida": T_ACCESO, "caminar": T_CAMINAR}
        for a, b, e in G.edges(data=True):
            ini.append(idx[a]); fin.append(idx[b]); tipo.append(cod.get(e["tipo"], T_OTRO))
            real.append(float(e.get("min_real", e["w"]))); lin_k.append(e.get("id_ld")); tramo.append(e.get("tramo"))
            espera.append(float(e.get("espera", 0.0)))
            peso = peso_caminar if e["tipo"] in ("acceso", "salida", "caminar") else 1.0
            costo.append(gp.PEN_SUBIDA if e["tipo"] == "subir" else peso * float(e["w"]))
        entran = [[] for _ in nodos]
        for k, j in enumerate(fin):
            entran[j].append(k)
        self.lin_k, self.tramo, self.tipo, self.espera0 = lin_k, tramo, tipo, espera
        self.subir = [k for k, t in enumerate(tipo) if t == T_SUBIR]
        self.cv2, self.int0 = cv2, int0
        m = odc.values
        self.lotes, self.par_od = [], []
        for jd, d in enumerate(odc.columns):
            r = idx.get(("D", d))
            if r is None:
                continue
            col = m[:, jd]
            dem = [(idx[("O", o)], float(col[io])) for io, o in enumerate(odc.index)
                   if col[io] > 0 and o != d and ("O", o) in idx]
            if dem:
                self.lotes.append((r, dem))
                self.par_od.append([(nodos[o][1], d) for o, _ in dem])
        self.celda_de = {idx[("O", o)]: o for o in odc.index if ("O", o) in idx}
        self.red = {"ini": ini, "fin": fin, "costo": costo, "tipo": tipo, "real": real, "entran": entran,
                    "origenes": None, "n_nodos": len(nodos), "lotes": self.lotes, "peso_espera": peso_espera,
                    "theta_lineas": theta_lineas}
        self.procesos = procesos
        self.pool = Pool(procesos, initializer=_iniciar, initargs=(self.red,)) if procesos > 1 else None

    def frecuencias(self, intervalos=None):
        """frecuencia efectiva de cada arista: subir = 1 / (intervalo × (1 + CV²)); las demás, infinita."""
        frec = [INF] * len(self.tipo)
        for k in self.subir:
            l = self.lin_k[k]
            h = (intervalos or {}).get(l, self.int0[l])
            frec[k] = 1.0 / (h * self.cv2[l])
        return frec

    def _map(self, f, tareas):
        if self.pool:
            return self.pool.map(f, tareas)
        _iniciar(self.red)
        return [f(t) for t in tareas]

    def costos(self, intervalos=None):
        frec = self.frecuencias(intervalos)
        n = max(1, self.procesos) * 3
        c = {}
        for parte in self._map(_costos, [(list(range(i, len(self.lotes), n)), frec) for i in range(n)]):
            for i, us in parte:
                for od, u in zip(self.par_od[i], us):
                    c[od] = u
        return c

    def asignar(self, mult=None, intervalos=None):
        """flujo por arista, totales y {celda de origen: [viajes, viajes × costo]} con la demanda × mult[(o, d)]."""
        frec = self.frecuencias(intervalos)
        n = max(1, self.procesos) * 3
        tareas = []
        for i in range(n):
            ids = list(range(i, len(self.lotes), n))
            mm = None if mult is None else [[mult.get(od, 0.0) for od in self.par_od[j]] for j in ids]
            tareas.append((ids, frec, mm))
        res = self._map(_asignar, tareas)
        flujo = np.sum([r[0] for r in res], axis=0)
        tot = np.sum([r[1] for r in res], axis=0)
        po = {}
        for r in res:
            for o, (q, qc) in r[2].items():
                a = po.setdefault(self.celda_de[o], [0.0, 0.0])
                a[0] += q
                a[1] += qc
        return flujo, tot, po

    def cerrar(self):
        if self.pool:
            self.pool.close()
            self.pool.join()


class Evaluador:
    def __init__(self, procesos=None, agrupar_destinos=None, peso_caminar=1.5, peso_espera=1.5, bus_kmh=None,
                 theta="defecto", theta_lineas=None):
        """peso_caminar y peso_espera: cuánto pesa un minuto a pie o esperando frente a uno en el bus al elegir el camino.
        Desde el 02-12-2026 la línea base usa 1.5 y 1.5 (decisión G27, aprobada por Pedro): extremo bajo de la
        literatura (Wardman et al. 2026; Banco Mundial 1.5; TAG M3.2 1.5-2.0 / 1.5-2.5). Hasta el 01-12-2026 eran 1.0 y
        1.0 (G19): los resultados anteriores (optimizaciones, finalistas, Morris) se obtuvieron con 1.0.
        Los minutos que se reportan son siempre los reales, sin peso.
        bus_kmh: escenario de velocidad del bus (G23, aprobado por Pedro el 30-11-2026). Todas las líneas de bus se
        multiplican por el mismo factor para que su mediana sea bus_kmh (se conservan sus diferencias); el tranvía no
        cambia. None = velocidades del Escenario 0 (mediana 22.1 km/h)."""
        # theta: dispersión del logit «solo bus» / «con tranvía» (G54). "defecto" = THETA_LOGIT (0.262, o None con la
        # opción todo_o_nada); None = todo o nada (v1.0).
        lin, par = gp.cargar_oferta()
        self.factor_bus = 1.0
        if bus_kmh:
            bus = lin.modo == "bus"
            self.factor_bus = bus_kmh / lin.loc[bus].drop_duplicates("linea").kmh.median()
            lin.loc[bus, "kmh"] = lin.loc[bus, "kmh"] * self.factor_bus
        fac = gp.factores_sumo(par)
        od = gp.cargar_demanda()
        zon, cel = gp.armar_celdas()
        odc = gp.demanda_celdas(od, cel)
        G = gp.construir_grafo(lin, par, fac)
        gp.conectar_celdas(G, par, cel)
        if FORZAR_SUBIDA:
            G = _forzar_subida(G)
        self.lin, self.par, self.G, self.odc = lin, par, G, odc
        li = lin.set_index("id_ld")
        # factor de la espera de cada línea (1 + CV²), para recalcular la espera con otro intervalo
        self.cv2 = {k: 1 + li.loc[k, "cv_intervalo"] ** 2 for k in li.index}
        self.int0 = li.intervalo_min.to_dict()
        self.intrazonal = float(np.trace(odc.values))
        self.theta = THETA_LOGIT if theta == "defecto" else theta
        self.theta_lineas = theta_lineas          # G58 (prueba): logit entre caminos a pie; None = estrategias óptimas
        self.pesos = {"caminar": peso_caminar, "espera": peso_espera, "tranvia": gp.F_TRANVIA}
        _sin_ahorro_de_energia()
        n_cpu = max(1, (os.cpu_count() or 2) - 2)
        if self.theta is None:
            self.procesos = procesos or n_cpu
            r = _RedAsignacion(G, odc, peso_caminar, peso_espera, self.procesos, self.cv2, self.int0, theta_lineas)
            self.redes = [r]
            # atributos de la v1.0 (los usan los diagnósticos que leen la red directamente)
            self.red, self.lotes, self.pool = r.red, r.lotes, r.pool
            self.lin_k, self.tramo, self.tipo, self.espera0, self.subir = r.lin_k, r.tramo, r.tipo, r.espera0, r.subir
            self.celda_de = {i: c for i, c in r.celda_de.items()}
            if self.pool is None:
                _iniciar(self.red)
        else:
            # dos redes, cada una con su grupo de procesos (máximo 6 cada una: memoria)
            self.procesos = procesos if procesos == 1 else (procesos or min(6, max(1, n_cpu // 2)))
            self.redes = [_RedAsignacion(H, odc, peso_caminar, peso_espera, self.procesos, self.cv2, self.int0, theta_lineas)
                          for H in (red_sin_tranvia(G), red_con_tranvia(G))]
            self.red = self.lotes = self.pool = None

    def frecuencias(self, intervalos=None):
        """frecuencias de la red de una capa (solo en modo todo o nada)."""
        return self.redes[0].frecuencias(intervalos)

    def flujos(self, intervalos=None):
        """[(red, flujo por arista en el orden de red.G.edges)] y totales: una red en todo o nada, dos en logit."""
        if self.theta is None:
            f, t, po = self.redes[0].asignar(None, intervalos)
            return [(self.redes[0], f)], t, po, None
        rb, rt = self.redes
        cb, ct = rb.costos(intervalos), rt.costos(intervalos)
        p = probabilidades(cb, ct, self.theta)
        fb, tb, pb = rb.asignar({od: 1.0 - p.get(od, 0.0) for od in cb}, intervalos)
        ft, tt, pt = rt.asignar(p, intervalos)
        po = {}
        for d in (pb, pt):
            for c, (q, qc) in d.items():
                a = po.setdefault(c, [0.0, 0.0])
                a[0] += q
                a[1] += qc
        return [(rb, fb), (rt, ft)], tb + tt, po, p

    def aristas_con_flujo(self, intervalos=None):
        """[(a, b, atributos, flujo)] con los nodos de la red de una capa (las dos redes del logit sumadas por arista
        original) y los totales; para los programas que necesitan el detalle por arista o parada."""
        redes, tot, _, _ = self.flujos(intervalos)
        suma, attr = {}, {}
        for r, flujo in redes:
            for k, (a, b, e) in enumerate(r.G.edges(data=True)):
                key = (nodo_original(a), nodo_original(b))
                suma[key] = suma.get(key, 0.0) + float(flujo[k])
                attr.setdefault(key, e)
        return [(a, b, attr[(a, b)], v) for (a, b), v in suma.items()], tot

    def evaluar(self, intervalos=None):
        redes, tot, po, p = self.flujos(intervalos)
        # costo generalizado medio por celda de origen (minutos; incluye esperas, transbordos y la preferencia por el
        # tranvía): para la restricción de que ningún barrio empeore. En logit, costo esperado P·C_tram + (1-P)·C_bus
        costo_celda = {c: qc / q for c, (q, qc) in po.items() if q > 0}
        carga, subidas = {}, {}
        sub_tranvia = sub_total = 0.0
        for r, flujo in redes:
            for k, v in enumerate(flujo):
                if v <= 0:
                    continue
                t = r.tipo[k]
                if t == T_VIAJAR:
                    carga[(r.lin_k[k], r.tramo[k])] = carga.get((r.lin_k[k], r.tramo[k]), 0.0) + v
                elif t == T_SUBIR:
                    subidas[r.lin_k[k]] = subidas.get(r.lin_k[k], 0.0) + v
                    sub_total += v
                    if r.lin_k[k].startswith(TRAM):
                        sub_tranvia += v
        t = {"viajes": tot[0], "acceso": tot[1], "espera": tot[2], "viaje": tot[3], "caminar": tot[4],
             "sin_camino": tot[5], "subidas": sub_total, "subidas_tranvia": sub_tranvia}
        return {"carga": carga, "subidas": subidas, "totales": t, "costo_celda": costo_celda,
                "indicadores": gp.indicadores_estrategias(t, self.intrazonal)}

    def cerrar(self):
        for r in self.redes:
            r.cerrar()


if __name__ == "__main__":
    import pandas as pd
    t0 = time.time()
    num = [int(a) for a in sys.argv[1:] if a.isdigit()]
    ev = Evaluador(procesos=num[0] if num else None, bus_kmh=17.8)
    print(f"preparar: {time.time() - t0:.1f} s; θ = {ev.theta}; {len(ev.redes)} red(es) × {ev.procesos} procesos; "
          f"{len(ev.redes[0].lotes)} destinos")
    for _ in range(3):
        t1 = time.time()
        r = ev.evaluar()
        print(f"evaluar: {time.time() - t1:.2f} s")
    for k, v in r["indicadores"].items():
        print(f"  {k}: {v}")
    t = r["totales"]
    print(f"  tranvía: {100 * t['subidas_tranvia'] / t['subidas']:.2f} % de las subidas; puerta a puerta "
          f"{(t['acceso'] + t['espera'] + t['viaje'] + t['caminar']) / t['viajes']:.2f} min")
    if ev.theta is not None:
        ev.cerrar()
        sys.exit()
    # comparación con la versión de 02_grafo_pasajeros.py (solo todo o nada)
    t2 = time.time()
    c0, s0, tot0 = gp.asignar_estrategias(ev.G, ev.odc)
    print(f"versión anterior: {time.time() - t2:.1f} s")
    ind0 = gp.indicadores_estrategias(tot0, ev.intrazonal)
    dif = {k: (ind0[k], r["indicadores"][k]) for k in ind0 if ind0[k] != r["indicadores"][k]}
    print("indicadores distintos:", dif or "ninguno")
    s = pd.DataFrame({"antes": pd.Series(s0), "ahora": pd.Series(r["subidas"])}).fillna(0)
    print(f"subidas por línea: diferencia máxima {(s.antes - s.ahora).abs().max():.4f} pasajeros/h")
    c = pd.DataFrame({"antes": pd.Series(c0), "ahora": pd.Series(r["carga"])}).fillna(0)
    print(f"carga por tramo: diferencia máxima {(c.antes - c.ahora).abs().max():.4f} pasajeros/h")
    # otra oferta: línea 7 cada 6 min en vez de 8
    t3 = time.time()
    r2 = ev.evaluar(intervalos={"7|Ida": 6.0, "7|Retorno": 6.0})
    print(f"línea 7 cada 6 min: {time.time() - t3:.2f} s; puerta a puerta {r2['indicadores']['min_puerta_a_puerta']} min; "
          f"subidas L7 {r['subidas'].get('7|Ida', 0) + r['subidas'].get('7|Retorno', 0):.0f} -> "
          f"{r2['subidas'].get('7|Ida', 0) + r2['subidas'].get('7|Retorno', 0):.0f}")
    ev.cerrar()
