"""
Diagnóstico de la subestimación del tranvía en la línea base del grafo (registro G27, 02-12-2026).

Línea base: bus 17.8 km/h (G24), pesos caminata 1.5 y espera 1.5 (G27), tranvía 0.6 (G6).
Preguntas:
  1. ¿Cuántos viajes podría servir el tranvía sin transbordo? (origen y destino a < 600 m de una parada del tranvía,
     en celdas distintas y con paradas más cercanas distintas). Si ese mercado es chico, el 5.4 % observado exige
     viajes con transbordo bus-tranvía o caminatas más largas.
  2. ¿Qué parte de ese mercado elige el tranvía en el modelo?
  3. Carga máxima por tramo del tranvía frente a su capacidad.
  4. Contraste de fuentes: parte del tranvía en datosmov 2025 (viajes por hora y modo) frente a las validaciones
     del Escenario 0 (DGM).
Uso (desde 02_DGM_Movilidad): py verificacion/15_diagnostico_tranvia.py [b2] [busNN]
  b2 = con el supuesto B2 (G21: el bus no va más rápido que el tráfico de la calle); busNN = otra velocidad del bus
Salida: verificacion/resultados/15_diagnostico_tranvia[_b2][_busNN].csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"
RADIO = 600


def datosmov_tranvia():
    out = {}
    tot_d, tot_h = pd.Series(0.0, index=["Bus", "Tranvía"]), pd.Series(0.0, index=["Bus", "Tranvía"])
    for f in ["viajes_laborales.xlsx", "viajes_no_laborales.xlsx"]:
        d = pd.read_excel(BASE / "datos_originales" / f, index_col=0)
        p = d.pivot_table(index="Franja Horaria", columns="Modo", values="Viajes", aggfunc="sum")[["Bus", "Tranvía"]]
        tot_d += p.sum()
        tot_h += p.loc[gp.HORA]
    out["datosmov_tranvia_dia_%"] = 100 * tot_d["Tranvía"] / tot_d.sum()
    out["datosmov_tranvia_7h_%"] = 100 * tot_h["Tranvía"] / tot_h.sum()
    out["datosmov_tranvia_viajes_dia"] = tot_d["Tranvía"]
    out["datosmov_bus_tranvia_viajes_dia"] = tot_d.sum()
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"]
    tr = e0.loc[e0.linea == "4000", "demanda_dia"].iloc[0]
    out["esc0_tranvia_viajes_dia"] = tr
    out["esc0_bus_tranvia_viajes_dia"] = e0.demanda_dia.sum()
    out["esc0_tranvia_%"] = 100 * tr / e0.demanda_dia.sum()
    return out


def main():
    evm._sin_ahorro_de_energia()
    b2 = "b2" in sys.argv
    kmh = next((float(a[3:]) for a in sys.argv if a.startswith("bus")), 17.8)
    gp.BUS_TRAFICO = b2
    ev = evm.Evaluador(procesos=1, bus_kmh=kmh)
    r = ev.evaluar()
    t = r["totales"]
    res = {"supuesto_b2": b2, "bus_kmh_mediana_escalada": kmh, "pesos": f"tranvia {gp.F_TRANVIA} / caminar {ev.pesos['caminar']} / espera {ev.pesos['espera']}",
           "tranvia_%": 100 * t["subidas_tranvia"] / t["subidas"], "subidas_tranvia_h": t["subidas_tranvia"],
           "subidas_h": t["subidas"], "viajes_h": t["viajes"]}

    # 1-2. mercado directo del tranvía
    _, cel = gp.armar_celdas()
    odc = ev.odc
    tr = ev.par[ev.par.id_ld.str.startswith("RUTA TRANVIA")].drop_duplicates("parada")
    pts = np.array([[g.representative_point().x, g.representative_point().y] for g in cel.loc[odc.index].geometry])
    d = np.hypot(pts[:, None, 0] - tr.x.values[None, :], pts[:, None, 1] - tr.y.values[None, :])
    dmin, pmas = d.min(axis=1), d.argmin(axis=1)
    cerca = dmin < RADIO
    m = odc.values.copy()
    np.fill_diagonal(m, 0)
    total = m.sum()
    directo = m[np.ix_(cerca, cerca)] * (pmas[cerca][:, None] != pmas[cerca][None, :])
    un_extremo = m[cerca].sum() + m[:, cerca].sum() - 2 * m[np.ix_(cerca, cerca)].sum()
    res.update({"celdas_cerca_tranvia": int(cerca.sum()), "celdas": len(cerca),
                "mercado_directo_viajes_h": directo.sum(), "mercado_directo_%": 100 * directo.sum() / total,
                "un_extremo_cerca_viajes_h": un_extremo, "un_extremo_cerca_%": 100 * un_extremo / total,
                "subidas_tranvia_sobre_mercado_directo_%": 100 * t["subidas_tranvia"] / directo.sum()})

    # 3. carga por tramo del tranvía
    carga = pd.Series({k: v for k, v in r["carga"].items() if k[0].startswith("RUTA TRANVIA")})
    res["carga_max_tramo_tranvia_h"] = carga.max() if len(carga) else 0
    li = ev.lin.set_index("id_ld")
    tram = li[li.modo == "tranvia"]
    res["capacidad_tranvia_h_sentido"] = float((60 / tram.intervalo_min * 285).iloc[0])

    # velocidad efectiva de cada línea en el grafo (con B2 queda limitada por el tráfico)
    km, mins = {}, {}
    for a, b, e in ev.G.edges(data=True):
        if e.get("tipo") == "viajar":
            k = e["id_ld"]
            mins[k] = mins.get(k, 0.0) + e["min_real"]
    for k, g in ev.par.groupby("id_ld"):
        km[k] = (g.pos_m.max() - g.pos_m.min()) / 1000
    v = pd.Series({k: km[k] / (mins[k] / 60) for k in mins if mins[k] > 0})
    bus = [k for k in v.index if not k.startswith("RUTA TRANVIA")]
    res["bus_kmh_efectiva_mediana"] = v[bus].median()
    res["tranvia_kmh"] = v.drop(bus).median()

    # 4. contraste de fuentes
    res.update(datosmov_tranvia())
    ev.cerrar()
    s = pd.Series(res)
    suf = ("_b2" if b2 else "") + ("" if kmh == 17.8 else f"_bus{kmh:g}")
    s.to_csv(OUT / f"15_diagnostico_tranvia{suf}.csv", header=["valor"], encoding="utf-8-sig")
    print(s.to_string())


if __name__ == "__main__":
    main()
