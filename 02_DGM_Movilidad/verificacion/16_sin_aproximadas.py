"""
Criterio 2b de la aceptación de la línea base (criterios_aceptacion_linea_base.md): las paradas ubicadas en forma
aproximada (G17: puntos del recorrido municipal ubicados sin nombre exacto) son menos del 5 % del total, o quitarlas
no cambia los resultados. Pedido por Pedro el 02-12-2026.

Compara la línea base (bus 17.8 km/h, pesos G27) con y sin esas paradas (opción `sin_aproximadas` del grafo):
parte del tranvía, puerta a puerta, subidas por viaje, reparto entre líneas frente al Escenario 0 y subidas por línea.
Uso (desde 02_DGM_Movilidad): py verificacion/16_sin_aproximadas.py
Salidas: verificacion/resultados/16_sin_aproximadas.csv (resumen) y 16_sin_aproximadas_lineas.csv (por línea)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "optimizacion"))
import evaluador as evm  # noqa: E402

gp = evm.gp
OUT = BASE / "verificacion" / "resultados"


def correr(aprox):
    gp.APROXIMAR = aprox
    ev = evm.Evaluador(procesos=1, bus_kmh=17.8)
    r = ev.evaluar()
    ev.cerrar()
    t = r["totales"]
    par = ev.par
    n_aprox = int(par.origen.str.contains("aproximad", case=False, na=False).sum()) if "origen" in par else None
    lin = ev.lin.copy()
    lin["subidas_h"] = lin.id_ld.map(r["subidas"]).fillna(0)
    por_linea = lin.groupby("linea_esc0").subidas_h.sum()
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = pd.DataFrame({"mod": por_linea}).join(e0.demanda_dia.rename("dem"), how="inner").dropna()
    val["mod_p"], val["obs_p"] = val["mod"] / val["mod"].sum(), val.dem / val.dem.sum()
    g = val[val.obs_p * val["mod"].sum() >= 150]
    res = {"paradas_en_recorridos": len(par), "paradas_distintas": par.parada.nunique(),
           "tranvia_%": 100 * t["subidas_tranvia"] / t["subidas"], "subidas_tranvia_h": t["subidas_tranvia"],
           "puerta_min": (t["acceso"] + t["espera"] + t["viaje"] + t["caminar"]) / t["viajes"],
           "subidas_por_viaje": t["subidas"] / t["viajes"], "sin_camino": t["sin_camino"],
           "pearson_lineas": val.mod_p.corr(val.obs_p), "spearman_lineas": g.mod_p.corr(g.obs_p, method="spearman"),
           "lineas_ok_%": 100 * ((g.mod_p - g.obs_p).abs() / g.obs_p < 0.25).mean()}
    return res, por_linea, par


def main():
    evm._sin_ahorro_de_energia()
    con, l_con, par_con = correr(True)
    sin, l_sin, par_sin = correr(False)
    # paradas que solo existen con la ubicación aproximada
    k_con = set(zip(par_con.id_ld, par_con.parada))
    k_sin = set(zip(par_sin.id_ld, par_sin.parada))
    solo_aprox = len(k_con - k_sin)
    d = pd.DataFrame({"con_aproximadas": con, "sin_aproximadas": sin})
    d["diferencia"] = d.con_aproximadas - d.sin_aproximadas
    d.loc["paradas_aproximadas_en_recorridos", ["con_aproximadas", "diferencia"]] = [solo_aprox, solo_aprox]
    d.loc["paradas_aproximadas_%", "con_aproximadas"] = 100 * solo_aprox / len(par_con)
    lineas = pd.DataFrame({"con": l_con, "sin": l_sin}).fillna(0)
    lineas["dif_%"] = 100 * (lineas.con - lineas.sin) / lineas.sin.where(lineas.sin > 0)
    d.loc["corr_subidas_por_linea", "con_aproximadas"] = lineas.con.corr(lineas.sin)
    d.loc["lineas_con_cambio_>10%", "con_aproximadas"] = int((lineas["dif_%"].abs() > 10).sum())
    d.to_csv(OUT / "16_sin_aproximadas.csv", encoding="utf-8-sig")
    lineas.round(1).sort_values("dif_%").to_csv(OUT / "16_sin_aproximadas_lineas.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(d.round(3).to_string())
    print(lineas.round(1).sort_values("dif_%").head(6).to_string())
    print(lineas.round(1).sort_values("dif_%").tail(6).to_string())


if __name__ == "__main__":
    main()
