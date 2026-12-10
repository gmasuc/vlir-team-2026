"""
Verificación 2: consistencia interna del grafo de pasajeros de Cuenca (situación actual, 7:00-8:00).

No compara con la realidad: revisa que el grafo esté bien armado y que la asignación no pierda ni invente pasajeros.
  A. Oferta: cada línea tiene velocidad, intervalo e irregularidad en rangos posibles; paradas en orden; tramos sin
     largos imposibles; largo de la línea por paradas parecido al largo del recorrido.
  B. Tiempo de cada línea: la suma de sus tramos debe ser igual al largo / velocidad observada del Escenario 0
     (02_grafo_pasajeros.py reparte la velocidad con SUMO pero dice conservar el tiempo total de la línea).
     Desde G32 el tope 0.95 × autos medidos solo puede alargar el tiempo de las líneas con tramos en esas avenidas.
  C. Velocidad de cada tramo: sin tramos absurdamente lentos o rápidos.
  D. Conservación: en cada parada y línea entra lo mismo que sale; todo lo que sale de un origen llega a su destino.
  E. Cuadre del costo: costo generalizado de cada origen = peso × acceso + peso × espera + viaje (con el peso del
     tranvía) + peso × caminata + penalización × subidas.
  F. Demanda: viajes de la matriz = asignados + sin camino + dentro de la misma celda.

Uso:  py verificacion/02_consistencia_grafo.py
Salida: verificacion/resultados/02_*.csv y 02_resumen.txt
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
OPT = AQUI.parents[0] / "optimizacion"
sys.path.insert(0, str(OPT))
OUT = AQUI / "resultados"


def revisar():
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    ev = ev_mod.Evaluador(bus_kmh=17.8, theta=None)   # línea base (G24), red de una capa (todo o nada)
    frec = ev.frecuencias()
    n = ev.procesos * 3
    lotes = [(list(range(i, len(ev.lotes), n)), frec) for i in range(n)]
    res = ev.pool.map(ev_mod._destinos, lotes) if ev.pool else [ev_mod._destinos(x) for x in lotes]
    ev.cerrar()
    flujo = np.sum([r[0] for r in res], axis=0)
    tot = np.sum([r[1] for r in res], axis=0)
    po = {}
    for r in res:
        for o, (q, qc) in r[2].items():
            a = po.setdefault(o, [0.0, 0.0]); a[0] += q; a[1] += qc
    R = ev.red
    ini, fin, costo, tipo = map(np.array, (R["ini"], R["fin"], R["costo"], R["tipo"]))
    lin, par, G = ev.lin.set_index("id_ld"), ev.par, ev.G
    informe, ok = [], {}

    # ---------------- A. oferta
    a = lin[["linea", "modo", "fuente", "kmh", "intervalo_min", "cv_intervalo", "largo_km"]].copy()
    a["faltan_datos"] = a[["kmh", "intervalo_min", "cv_intervalo"]].isna().any(axis=1)
    a["fuera_de_rango"] = ~a.kmh.between(5, 60) | ~a.intervalo_min.between(2, 120) | ~a.cv_intervalo.between(0, 1.5)
    g = par.sort_values(["id_ld", "k"]).groupby("id_ld")
    a["paradas"] = g.size()
    a["en_orden"] = g.pos_m.apply(lambda s: bool(np.all(np.diff(s.values) > 0)))
    d = par.sort_values(["id_ld", "k"]).groupby("id_ld").pos_m.diff()
    par2 = par.sort_values(["id_ld", "k"]).assign(tramo_m=d)
    a["tramo_max_m"] = par2.groupby("id_ld").tramo_m.max()
    a["tramo_mediana_m"] = par2.groupby("id_ld").tramo_m.median()
    a["km_entre_paradas"] = g.pos_m.apply(lambda s: (s.max() - s.min()) / 1000)
    a["cubre_%_recorrido"] = 100 * a.km_entre_paradas / a.largo_km
    ok["A_sin_datos_faltantes"] = not a.faltan_datos.any()
    ok["A_en_rango"] = not a.fuera_de_rango.any()
    ok["A_paradas_en_orden"] = bool(a.en_orden.all())
    informe.append(f"A. {len(a)} recorridos (línea y sentido). Fuente de velocidad/intervalo: "
                   f"{a.fuente.value_counts().to_dict()}. Faltan datos: {int(a.faltan_datos.sum())}; fuera de rango: "
                   f"{int(a.fuera_de_rango.sum())}; paradas fuera de orden: {int((~a.en_orden).sum())}.")
    largos = a[a.tramo_max_m > 2000]
    informe.append(f"   Recorridos con algún tramo entre paradas > 2 km: {len(largos)} "
                   f"({', '.join(f'{k} ({v / 1000:.1f} km)' for k, v in largos.tramo_max_m.sort_values(ascending=False).head(8).items())}).")
    corto = a[a["cubre_%_recorrido"] < 90]
    informe.append(f"   Recorridos donde las paradas cubren < 90 % del largo: {len(corto)} "
                   f"({', '.join(f'{k} ({v:.0f} %)' for k, v in corto['cubre_%_recorrido'].sort_values().head(8).items())}).")

    # ---------------- B y C. tiempo y velocidad por tramo
    pos = par.set_index(["id_ld", "k"]).pos_m.to_dict()
    filas = []
    for u_, v_, e in G.edges(data=True):
        if e["tipo"] == "viajar":
            k = e["id_ld"]
            dist = pos[(k, v_[2])] - pos[(k, u_[2])]
            filas.append({"id_ld": k, "tramo": u_[2], "m": dist, "min": e["min_real"], "kmh": dist / e["min_real"] * 60 / 1000})
    t = pd.DataFrame(filas)
    b = t.groupby("id_ld").agg(m=("m", "sum"), min_grafo=("min", "sum"))
    b["min_observado"] = b.m / (lin.kmh.reindex(b.index) * 1000 / 60)
    b["razon"] = b.min_grafo / b.min_observado
    a = a.join(b[["min_grafo", "min_observado", "razon"]])
    # G32 (09-12-2026): el tope 0.95 × autos medidos por la UDA solo puede frenar al bus. En las líneas sin tramos con
    # tope el tiempo debe conservarse (±2 %); en las que tienen tope, no puede quedar por debajo del observado.
    con_tope = {k for (k, _, _) in gp.limite_uda()} if gp.LIMITE_UDA else set()
    tope = b.index.isin(list(con_tope))
    ok["B_tiempo_linea_conservado"] = bool(b.razon[~tope].between(0.98, 1.02).all() and (b.razon[tope] >= 0.98).all())
    informe.append(f"B. Líneas sin tramos con tope G32: {int((~tope).sum())}, razón mín {b.razon[~tope].min():.3f}, "
                   f"máx {b.razon[~tope].max():.3f}. Con tope: {int(tope.sum())}, razón mín {b.razon[tope].min():.3f}.")
    informe.append(f"B. Tiempo de la línea en el grafo / tiempo con la velocidad observada: mediana {b.razon.median():.3f}, "
                   f"mín {b.razon.min():.3f}, máx {b.razon.max():.3f}; recorridos fuera de ±2 %: {int((~b.razon.between(0.98, 1.02)).sum())} "
                   f"({', '.join(f'{k} ({v:.2f})' for k, v in b.razon[~b.razon.between(0.98, 1.02)].sort_values().items())}).")
    lento, rapido = t[t.kmh < 4], t[t.kmh > 70]
    ok["C_velocidades_tramo"] = lento.empty and rapido.empty
    informe.append(f"C. Velocidad por tramo (km/h): mediana {t.kmh.median():.1f}, percentil 1 {t.kmh.quantile(.01):.1f}, "
                   f"percentil 99 {t.kmh.quantile(.99):.1f}; tramos < 4 km/h: {len(lento)}; > 70 km/h: {len(rapido)}.")
    t.to_csv(OUT / "02_tramos.csv", index=False, encoding="utf-8-sig")

    # ---------------- D. conservación
    nn = R["n_nodos"]
    entra = np.bincount(fin, weights=flujo, minlength=nn)
    sale = np.bincount(ini, weights=flujo, minlength=nn)
    origen = np.zeros(nn)
    for o, (q, _) in po.items():
        origen[o] += q
    nodos = list(G.nodes)
    balance = entra - sale + origen                         # en nodos intermedios debe ser 0; en destinos = lo que llega
    es_d = np.array([x[0] == "D" for x in nodos])
    es_o = np.array([x[0] == "O" for x in nodos])
    inter = ~es_d & ~es_o
    err_inter = np.abs(balance[inter]).max()
    ok["D_conservacion_paradas"] = err_inter < 1e-6
    ok["D_todo_llega"] = abs(entra[es_d].sum() - tot[0]) < 1e-6 * tot[0]
    informe.append(f"D. Desbalance máximo en paradas y líneas: {err_inter:.2e} pasajeros/h. Llegan a destinos "
                   f"{entra[es_d].sum():.1f}; asignados {tot[0]:.1f}; salen de orígenes {sale[es_o].sum():.1f}.")

    # ---------------- E. cuadre del costo
    gen = sum(qc for _, qc in po.values())
    # los totales de caminata y espera vienen en minutos reales; el costo generalizado los pondera (G27, 1.5 y 1.5)
    pc, pe = ev.pesos["caminar"], ev.pesos["espera"]
    partes = {"acceso_salida": pc * tot[1], "espera": pe * tot[2],
              "viaje_ponderado": float((flujo * costo)[tipo == ev_mod.T_VIAJAR].sum()),
              "caminata": pc * tot[4], "penalizacion": gp.PEN_SUBIDA * float(flujo[tipo == ev_mod.T_SUBIR].sum())}
    suma = sum(partes.values())
    ok["E_costo_cuadra"] = abs(gen - suma) < 1e-6 * gen
    informe.append(f"E. Costo generalizado total {gen:,.1f} pasajero-min; suma de partes {suma:,.1f} "
                   f"(diferencia {100 * (gen - suma) / gen:.4f} %). Partes: "
                   + ", ".join(f"{k} {v / tot[0]:.2f} min" for k, v in partes.items()) + ".")

    # ---------------- F. demanda
    total = float(ev.odc.values.sum())
    ok["F_demanda_completa"] = abs(total - (tot[0] + tot[5] + ev.intrazonal)) < 1e-6 * total
    informe.append(f"F. Matriz {total:,.1f} viajes/h = asignados {tot[0]:,.1f} + sin camino {tot[5]:,.1f} + "
                   f"misma celda {ev.intrazonal:,.1f} ({100 * ev.intrazonal / total:.1f} %).")

    # líneas sin pasajeros y paradas a las que nadie llega
    sub = pd.Series({ev.lin_k[k]: 0.0 for k in ev.subir})
    for k in ev.subir:
        sub[ev.lin_k[k]] += flujo[k]
    a["subidas_h"] = sub
    informe.append(f"   Recorridos con menos de 10 subidas por hora: {int((sub < 10).sum())} "
                   f"({', '.join(f'{k} ({v:.0f})' for k, v in sub[sub < 10].sort_values().items())}).")
    a.to_csv(OUT / "02_recorridos.csv", encoding="utf-8-sig")
    return informe, ok


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    informe, ok = revisar()
    txt = "\n".join(informe) + "\n\nControles:\n" + "\n".join(f"  {'SÍ' if v else 'NO'}  {k}" for k, v in ok.items())
    (OUT / "02_resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)
