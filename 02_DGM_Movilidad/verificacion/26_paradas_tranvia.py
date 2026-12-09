"""
26_paradas_tranvia.py — Reparto de las subidas del tranvía entre sus 27 paradas: modelo frente a lo observado (G51).

Observado: demanda anual 2023 por estación (Cazorla y Ávila-Ordóñez 2025, Latin American Transport Studies 3:100027,
Fig. 2), leída de los vectores del PDF (`referencias/1-s2.0-S2950024925000046-main.pdf`, página 5): las cuatro líneas
del gráfico son trazos con 27 puntos; la escala se ajusta con las etiquetas del eje (error máximo ~60 validaciones).
Modelo: subidas por parada de 7:00 a 8:00 de la línea base vigente (`optimizacion/subidas_por_parada/subidas_por_parada.csv`).

Uso:    py verificacion/26_paradas_tranvia.py
Salida: verificacion/resultados/26_cazorla_demanda_estaciones.csv, 26_paradas_tranvia.csv, 26_resumen.txt
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import sys
import unicodedata
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "verificacion" / "resultados"
PDF = BASE / "referencias" / "1-s2.0-S2950024925000046-main.pdf"
# nombre en el modelo -> nombre en Cazorla (el resto coincide)
ALIAS = {"Tomás Ordóñez (Huayna Cápac)": "Huayna Cápac", "Luis Cordero (Hermano Miguel)": "Hermano Miguel",
         "Ordoñez Lazo": "Ordóñez Lasso", "Parque del Molinero": "Parque del…"}
TRAMO = {**{f"T{i}": "sur" for i in range(1, 7)}, **{f"T{i}": "norte" for i in range(17, 21)}}


def norm(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def leer_figura():
    p = fitz.open(PDF)[4]
    ys = {}
    for b in p.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                t = s["text"].strip()
                if t.isdigit() and s["bbox"][0] < 170 and 590 < s["bbox"][1] < 660:
                    ys[int(t)] = (s["bbox"][1] + s["bbox"][3]) / 2
    v = np.array(sorted(ys))
    a, b = np.polyfit([ys[k] for k in v], v, 1)
    nombres = [bl[4].strip() for bl in sorted(p.get_text("blocks")) if 650 < bl[1] < 662 and bl[0] > 160]
    anio = {(0.36, 0.61, 0.83): "2023", (0.93, 0.49, 0.19): "2022", (0.65, 0.65, 0.65): "2021", (1.0, 0.75, 0.0): "2020"}
    cols = {}
    for d in p.get_drawings():
        if len(d["items"]) == 26:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            cols[anio[tuple(round(c, 2) for c in d["color"])]] = [max(0.0, a * q.y + b) for q in pts]
    t = pd.DataFrame(cols)[["2023", "2022", "2021", "2020"]].round(-2)
    t.insert(0, "estacion", [n.replace("M. 3 de…", "M. 3 de Noviembre") for n in nombres])
    assert len(t) == 27
    return t


if __name__ == "__main__":
    obs = leer_figura()
    obs.to_csv(OUT / "26_cazorla_demanda_estaciones.csv", index=False, encoding="utf-8-sig")
    m = pd.read_csv(BASE / "optimizacion" / "subidas_por_parada" / "subidas_por_parada.csv", dtype={"parada": str})
    m = m[m.modo == "tranvía"].copy()
    m["estacion"] = m.nombre.replace(ALIAS)
    m["tramo"] = m.parada.str.rstrip("ns").map(TRAMO).fillna("centro")
    o = obs.set_index(obs.estacion.map(norm))
    m["obs_2023"] = m.estacion.map(norm).map(o["2023"])
    assert m.obs_2023.notna().all(), m[m.obs_2023.isna()].estacion.tolist()
    m["parte_modelo_%"] = 100 * m.subidas_h / m.subidas_h.sum()
    m["parte_obs_%"] = 100 * m.obs_2023 / m.obs_2023.sum()
    m["razon"] = (m["parte_modelo_%"] / m["parte_obs_%"]).round(2)
    t = m[["parada", "estacion", "tramo", "subidas_h", "obs_2023", "parte_modelo_%", "parte_obs_%", "razon"]]
    t = t.sort_values("parte_obs_%", ascending=False).round(1)
    t.to_csv(OUT / "26_paradas_tranvia.csv", index=False, encoding="utf-8-sig")
    rho = spearmanr(m.subidas_h, m.obs_2023).statistic
    tr = m.groupby("tramo")[["parte_modelo_%", "parte_obs_%"]].sum().round(1)
    lin = ["G51 — subidas del tranvía por parada: modelo (7-8 h) frente a Cazorla 2023 (anual)",
           f"Orden (Spearman) entre las 27 paradas: {rho:.2f} (criterio >= 0.7)",
           f"Suma observada 2023: {obs['2023'].sum():,.0f} validaciones/año", "", "Parte de cada tramo (%):",
           tr.to_string()]
    txt = "\n".join(lin)
    (OUT / "26_resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print()
    print(t.to_string(index=False))


def subidas_bajadas_modelo():
    """Análisis posterior (no registrado antes): subidas + bajadas por parada del tranvía de 7:00 a 8:00. Con viajes de
    ida y vuelta, las subidas de todo el día en una parada se parecen a sus subidas + bajadas de una hora pico."""
    sys.path.insert(0, str(BASE / "optimizacion"))
    import evaluador as evm
    evm._sin_ahorro_de_energia()
    ev = evm.Evaluador(bus_kmh=17.8)
    aristas, _ = ev.aristas_con_flujo()
    ev.cerrar()
    sub, baj = {}, {}
    for a, b, e, v in aristas:
        if not str(e.get("id_ld", "")).startswith("RUTA TRANVIA"):
            continue
        if e["tipo"] == "subir":
            sub[a[1]] = sub.get(a[1], 0.0) + v
        elif e["tipo"] == "bajar":
            baj[b[1]] = baj.get(b[1], 0.0) + v
    return pd.DataFrame({"sube_h": pd.Series(sub), "baja_h": pd.Series(baj)}).fillna(0.0)


if __name__ == "__main__" and "posterior" in sys.argv:
    sb = subidas_bajadas_modelo()
    m["sube_h"] = m.parada.map(sb.sube_h)
    m["baja_h"] = m.parada.map(sb.baja_h)
    m["mov_h"] = m.sube_h + m.baja_h
    m["parte_mov_%"] = 100 * m.mov_h / m.mov_h.sum()
    rho2 = spearmanr(m.mov_h, m.obs_2023).statistic
    tr2 = m.groupby("tramo")[["parte_mov_%", "parte_obs_%"]].sum().round(1)
    t2 = m[["parada", "estacion", "tramo", "sube_h", "baja_h", "parte_mov_%", "parte_obs_%"]].sort_values(
        "parte_obs_%", ascending=False).round(1)
    t2.to_csv(OUT / "26_paradas_tranvia_posterior.csv", index=False, encoding="utf-8-sig")
    txt2 = (f"\n\nANÁLISIS POSTERIOR (no registrado antes): subidas + bajadas del modelo\n"
            f"Orden (Spearman) entre las 27 paradas: {rho2:.2f}\nParte de cada tramo (%):\n{tr2.to_string()}")
    with open(OUT / "26_resumen.txt", "a", encoding="utf-8") as f:
        f.write(txt2)
    print(txt2)
    print(t2.to_string(index=False))
