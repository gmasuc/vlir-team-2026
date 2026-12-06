"""
Subidas y bajadas estimadas por parada en la hora pico de la mañana (7:00-8:00), situación actual.

Sale del grafo de pasajeros (02_grafo_pasajeros.py, versión rápida evaluador.py): demanda de transporte público de
7:00 a 8:00 (datosmov 2025, matriz origen-destino), asignada a la red actual de buses y tranvía con estrategias
óptimas (Spiess y Florian, 1989). Es una estimación del modelo, no un conteo: las subidas incluyen las de transbordo.

Contraste: las 10 paradas con más validaciones anuales de la tarjeta Movilízate en 2023 (informe DGM 2025, transcritas
en datos/demanda_dgm_2023.csv). Solo se comparan posiciones (el dato observado es anual y de todo el día).

Uso:  py optimizacion/07_subidas_por_parada.py
Salida: optimizacion/subidas_por_parada/ (subidas_por_parada.csv, subidas_por_parada.xlsx, mapa_subidas.png,
        contraste_top10.csv, resumen.txt)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from evaluador import Evaluador, _destinos  # noqa: E402

BASE = AQUI.parent
OUT = AQUI / "subidas_por_parada"


def normalizar(s):
    s = unicodedata.normalize("NFKD", str(s).upper()).encode("ascii", "ignore").decode()
    return " ".join(s.replace("-", " ").replace(".", " ").split())


# en Windows los procesos del evaluador vuelven a importar este archivo: todo lo que corre va bajo __main__
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev = Evaluador(bus_kmh=17.8)          # línea base vigente: bus 17.8 km/h (G24), pesos 1.5/1.5 (G27)
    # flujo por arista (mismo cálculo que Evaluador.evaluar, conservando el detalle por arista)
    frec = ev.frecuencias()
    n = ev.procesos * 3
    lotes = [(list(range(i, len(ev.lotes), n)), frec) for i in range(n)]
    res = ev.pool.map(_destinos, lotes) if ev.pool else [_destinos(x) for x in lotes]
    flujo = np.sum([r[0] for r in res], axis=0)
    tot = np.sum([r[1] for r in res], axis=0)
    ev.cerrar()

    # aristas en el mismo orden con que el evaluador armó sus vectores
    sub, baj, lin_parada = {}, {}, {}
    for k, (a, b, e) in enumerate(ev.G.edges(data=True)):
        v = float(flujo[k])
        if e["tipo"] == "subir":
            p = a[1]
            sub[p] = sub.get(p, 0.0) + v
            linea = e["id_ld"].split("|")[0]
            lin_parada.setdefault(p, set()).add(linea)
        elif b[0] == "S" and a[0] == "R":           # bajar del vehículo a la parada
            baj[b[1]] = baj.get(b[1], 0.0) + v
            lin_parada.setdefault(b[1], set()).add(a[1].split("|")[0])

    par = ev.par.drop_duplicates("parada").set_index("parada")
    a_geo = pyproj.Transformer.from_crs(32717, 4326, always_xy=True)
    filas = []
    for p, r in par.iterrows():
        lon, lat = a_geo.transform(r.x, r.y)
        lineas = sorted(lin_parada.get(p, []), key=lambda x: (len(x), x))
        filas.append({"parada": p, "nombre": r.nombre,
                      "modo": "tranvía" if any(l.startswith("RUTA TRANVIA") for l in lineas) else "bus",
                      "lineas": ", ".join("Tranvía" if l.startswith("RUTA TRANVIA") else l for l in lineas),
                      "subidas_h": round(sub.get(p, 0.0)), "bajadas_h": round(baj.get(p, 0.0)),
                      "lat": round(lat, 6), "lon": round(lon, 6)})
    t = pd.DataFrame(filas).sort_values("subidas_h", ascending=False).reset_index(drop=True)
    t.insert(0, "puesto", np.arange(1, len(t) + 1))
    t.to_csv(OUT / "subidas_por_parada.csv", index=False, encoding="utf-8-sig")
    t.to_excel(OUT / "subidas_por_parada.xlsx", index=False)

    # contraste con las 10 paradas con más validaciones en 2023
    d = pd.read_csv(BASE / "datos" / "demanda_dgm_2023.csv")
    top = d[d.tipo == "parada_anual"].reset_index(drop=True)
    t["n"] = t.nombre.map(normalizar)
    con = []
    for i, r in top.iterrows():
        partes = [normalizar(x) for x in str(r.nombre).split(" - ")]
        m = t[t.n.apply(lambda s: all(q in s for q in partes))]
        if m.empty:                                   # nombre compuesto: basta la parte más específica
            m = t[t.n.str.contains(partes[-1], regex=False)]
        con.append({"puesto_2023": i + 1, "parada_2023": r.nombre, "validaciones_2023": int(r.valor),
                    "paradas_del_modelo": "; ".join(m.nombre.head(3)) if len(m) else "sin coincidencia por nombre",
                    "mejor_puesto_modelo": int(m.puesto.min()) if len(m) else None,
                    "subidas_h_modelo": int(m.subidas_h.max()) if len(m) else None})
    con = pd.DataFrame(con)
    con.to_csv(OUT / "contraste_top10.csv", index=False, encoding="utf-8-sig")

    total = t.subidas_h.sum()
    tr = t[t.modo == "tranvía"].subidas_h.sum()
    txt = (f"Viajes asignados: {tot[0]:.0f} por hora; subidas: {total:.0f} (incluye transbordos); "
           f"tranvía: {tr:.0f} ({100 * tr / total:.1f} %)\n"
           f"Paradas: {len(t)}; con al menos 1 subida por hora: {(t.subidas_h >= 1).sum()}\n"
           f"Las 20 primeras concentran el {100 * t.subidas_h.head(20).sum() / total:.0f} % de las subidas\n")
    (OUT / "resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(t.head(15).drop(columns=["n"]).to_string(index=False))
    print(con.to_string(index=False))

    import matplotlib.pyplot as plt  # noqa: E402
    from shapely import wkt  # noqa: E402
    lin = pd.read_csv(BASE / "datos" / "derivados" / "lineas_recorrido.csv")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    for _, r in lin.sort_values("modo").iterrows():                     # el tranvía se dibuja encima
        g = wkt.loads(r.wkt)
        for s in getattr(g, "geoms", [g]):
            x, y = s.xy
            ax.plot(x, y, lw=2.4 if r.modo == "tranvia" else 0.4,
                    c="#2ca02c" if r.modo == "tranvia" else "#bbbbbb", zorder=3 if r.modo == "tranvia" else 1)
    s = t[t.subidas_h > 0]
    xy = par.loc[s.parada, ["x", "y"]].to_numpy()
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=4 + s.subidas_h / 6, c=s.subidas_h, cmap="Reds", vmin=0,
                    vmax=np.percentile(s.subidas_h, 98), edgecolor="#333", linewidth=0.3, zorder=2)
    # encuadre: el área urbana donde están casi todas las subidas (sin los extremos de los recorridos rurales)
    peso = s.subidas_h.to_numpy()
    orden = np.argsort(xy[:, 0]); cx = np.cumsum(peso[orden]) / peso.sum()
    x0, x1 = xy[orden][np.searchsorted(cx, 0.005), 0], xy[orden][np.searchsorted(cx, 0.995), 0]
    orden = np.argsort(xy[:, 1]); cy = np.cumsum(peso[orden]) / peso.sum()
    y0, y1 = xy[orden][np.searchsorted(cy, 0.005), 1], xy[orden][np.searchsorted(cy, 0.995), 1]
    ax.set_xlim(x0 - 500, x1 + 500)
    ax.set_ylim(y0 - 500, y1 + 500)
    for k, (_, r) in enumerate(t.head(10).iterrows()):
        x, y = par.loc[r.parada, ["x", "y"]]
        dx, dy = [(14, 10), (-18, 10), (14, -14), (-18, -14)][k % 4]
        ax.annotate(str(r.puesto), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#333", lw=0.5),
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#333"), zorder=4)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Subidas estimadas por hora (7:00-8:00)")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Subidas estimadas por parada, hora pico de la mañana\n(gris: líneas de bus; verde: tranvía; números: 10 primeras)")
    fig.tight_layout()
    fig.savefig(OUT / "mapa_subidas.png", dpi=150)
