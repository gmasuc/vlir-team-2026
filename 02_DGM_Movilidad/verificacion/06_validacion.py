"""
Validación 6: aplica UNA SOLA VEZ los criterios de validación aprobados por Pedro el 12-11-2026
(analisis/informe/criterios_validacion.md, secciones 3, 4 y 7). Los criterios y las reglas de veredicto se fijaron
antes de mirar los resultados; si algo no pasa, no se ajusta el modelo (principio 2).

Partes (cada una en su propio proceso):
    py verificacion/06_validacion.py sumo     -> S-V1, S-V2, S-V4, S-V5 (lee salidas ya simuladas, no simula)
    py verificacion/06_validacion.py grafo    -> G-V1, G-V2, G-V3 (una evaluación del grafo; antes correr
                                                 optimizacion/07_subidas_por_parada.py con el grafo corregido)
Salidas: verificacion/resultados/06_validacion_<parte>.csv (una fila por criterio) y 06_detalle_<criterio>.csv
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
SIM = BASE / "simulacion_sumo"
OUT = AQUI / "resultados"
CORRIDA = "calibrada_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc"     # modelo calibrado adoptado (30-10-2026)
# corrida=<carpeta> valida otra corrida de SUMO (p. ej. la prueba S20, sufijo _pd); sus salidas van a una subcarpeta
_C = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("corrida=")), None)
if _C:
    CORRIDA, OUT = _C, OUT / f"corrida_{_C}"
PATRON_MIN = 0.7     # regla de veredicto (sección 7): «apto con limitaciones» si el orden se conserva (Spearman >= 0.7)


def geh(sim, obs):
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return np.sqrt(2 * (sim - obs) ** 2 / np.clip(sim + obs, 1, None))


def flujo_ok(sim, obs):
    """criterio de flujo de la TAG M3.1, Tabla 2: 100 veh/h si obs < 700; 15 % entre 700 y 2 700; 400 veh/h si > 2 700."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    tol = np.where(obs < 700, 100, np.where(obs <= 2700, 0.15 * obs, 400))
    return np.abs(sim - obs) <= tol


def veredicto(cumple, spearman):
    if cumple:
        return "apto"
    return "apto con limitaciones" if spearman is not None and spearman >= PATRON_MIN else "no apto"


def fila(cod, que, independiente, n, valor, umbral, cumple, spearman=None, nota=""):
    return {"criterio": cod, "que": que, "dato_independiente": independiente, "n": n, "resultado": valor,
            "umbral": umbral, "cumple": cumple, "spearman": None if spearman is None else round(spearman, 2),
            "veredicto": veredicto(cumple, spearman) if independiente != "no" else "solo ajuste (no es validación)",
            "nota": nota}


def flujos(cod, que, indep, sim, obs, nota=""):
    """S-V1 (GEH < 5) y S-V2 (criterio de flujo) sobre un mismo conjunto, > 85 % de los casos."""
    sim, obs = pd.Series(sim, dtype=float), pd.Series(obs, dtype=float)
    sp = sim.corr(obs, method="spearman")
    g = 100 * (geh(sim, obs) < 5).mean()
    f = 100 * (flujo_ok(sim, obs) | (geh(sim, obs) < 5)).mean()
    return [fila(f"S-V1 {cod}", f"GEH < 5, {que}", indep, len(obs), f"{g:.0f} %", "> 85 %", g > 85, sp, nota),
            fila(f"S-V2 {cod}", f"flujo o GEH aceptable, {que}", indep, len(obs), f"{f:.0f} %", "> 85 %", f > 85, sp,
                 f"volumen modelo/obs {100 * sim.sum() / obs.sum():.0f} %. {nota}")]


def parte_sumo():
    sys.path.insert(0, str(SIM))
    vi = importlib.import_module("validacion_independiente")
    tv = importlib.import_module("20_tiempos_viaje")
    vol = vi.volumenes_por_arista(CORRIDA)
    filas = []
    # 38 accesos contados: se usaron todos para elegir la configuración -> solo se informan como ajuste
    acc = pd.read_csv(SIM / "calibracion" / "ambos_v2" / "comparacion_accesos.csv")[["arista", "interseccion", "acceso", "contados"]]
    acc["modelo"] = acc.arista.map(vol).fillna(0)
    acc.to_csv(OUT / "06_detalle_conteos_autos.csv", index=False, encoding="utf-8-sig")
    filas += flujos("a", "38 accesos contados 2023 (autos)", "no", acc.modelo, acc.contados)
    # 18 intersecciones conflictivas (KML de la DGM): no se usaron para elegir el modelo adoptado
    sys.modules["validacion_independiente"].CONFIGS = {"modelo": CORRIDA}
    c = vi.conflictivas()
    c.to_csv(OUT / "06_detalle_conflictivas.csv", index=False, encoding="utf-8-sig")
    filas += flujos("b", "18 intersecciones conflictivas DGM (todo vehículo que entra)", "sí", c.modelo,
                    c.vehiculos_hora_pico, "La cifra de la DGM es el promedio en su hora pico; 6 de 18 tienen el pico a las 7:00.")
    c7 = c[c.pico_7am]
    filas += flujos("c", "6 conflictivas con pico a las 7:00", "sí", c7.modelo, c7.vehiculos_hora_pico)
    # buses contados en los mismos accesos (clase BUSES, nunca usados)
    b = pd.read_csv(SIM / "buses" / CORRIDA / "buses_accesos.csv")
    b.to_csv(OUT / "06_detalle_buses_accesos.csv", index=False, encoding="utf-8-sig")
    filas += flujos("d", "buses en los 38 accesos (clase BUSES 2023)", "sí", b.simulados, b.contados)
    # S-V3: no hay líneas de corte de 5 o más conteos
    filas.append(fila("S-V3", "líneas de corte", "—", 0, "sin datos", "< 5 % en 95 %", False, None,
                      "Validación faltante: los conteos son por intersección, no forman líneas de corte (D6)."))
    # S-V4: tiempos de viaje en auto frente a Google (15 % o 1 min, > 85 % de los trayectos)
    t = tv.tiempos_trayectos(CORRIDA).merge(tv.google(), on="n")
    t["ok"] = (t.min_modelo - t.google_medio).abs() <= np.maximum(0.15 * t.google_medio, 1.0)
    t.to_csv(OUT / "06_detalle_tiempos_google.csv", index=False, encoding="utf-8-sig")
    for nombre, sel, indep in [("10 trayectos pares (apartados)", t.n % 2 == 0, "sí"),
                               ("20 trayectos", t.n > 0, "parcial")]:
        s = t[sel]
        p = 100 * s.ok.mean()
        filas.append(fila("S-V4", f"tiempo en auto vs Google, {nombre}", indep, len(s), f"{p:.0f} %", "> 85 %", p > 85,
                          s.min_modelo.corr(s.google_medio, method="spearman"),
                          f"modelo/Google {100 * s.min_modelo.sum() / s.google_medio.sum():.0f} %"))
    # S-V5: tiempo del bus por línea frente a la velocidad observada del Escenario 0 (25 %, > 85 % de las líneas)
    e0 = pd.read_csv(BASE / "datos" / "derivados" / "escenario0_lineas_lv.csv")
    e0 = e0[e0.tipo == "Normal"].assign(linea=lambda d: d.linea.astype(str).str.upper()).set_index("linea")
    v = pd.read_csv(SIM / "buses" / CORRIDA / "velocidad_lineas.csv")
    v = v[(v.modo == "bus") & ~v.sospechosa].assign(linea=lambda d: d.linea.astype(str).str.upper())
    g = v.groupby("linea").kmh_sim.mean().to_frame().join(e0.vo_pico, how="inner")
    g["tiempo_modelo/obs"] = g.vo_pico / g.kmh_sim          # mismo largo: el tiempo es inverso a la velocidad
    g["ok"] = (g["tiempo_modelo/obs"] - 1).abs() <= 0.25
    g.to_csv(OUT / "06_detalle_bus_lineas.csv", encoding="utf-8-sig")
    p = 100 * g.ok.mean()
    filas.append(fila("S-V5", "tiempo del bus por línea vs Escenario 0", "parcial", len(g), f"{p:.0f} %", "> 85 %",
                      p > 85, g.kmh_sim.corr(g.vo_pico, method="spearman"),
                      f"mediana tiempo modelo/obs {g['tiempo_modelo/obs'].median():.2f}"))
    return filas


def parte_grafo():
    sys.path.insert(0, str(BASE / "optimizacion"))
    ev_mod = importlib.import_module("evaluador")
    gp = ev_mod.gp
    ev = ev_mod.Evaluador(bus_kmh=17.8)          # línea base vigente: bus 17.8 km/h (G24), pesos 1.5/1.5 (G27)
    r = ev.evaluar()
    ev.cerrar()
    lin = ev.lin.copy()
    lin["subidas_h"] = lin.id_ld.map(r["subidas"]).fillna(0)
    e0 = pd.read_csv(gp.D / "derivados" / "escenario0_lineas_lv.csv", dtype={"linea": str})
    e0 = e0[e0.tipo != "Alargue"].set_index("linea")
    val = lin.groupby("linea_esc0").agg(subidas_h=("subidas_h", "sum")).reset_index()
    val["dem"] = val.linea_esc0.map(e0.demanda_dia)
    val = val.dropna(subset=["dem"])
    val["mod_%"] = 100 * val.subidas_h / val.subidas_h.sum()
    val["obs_%"] = 100 * val.dem / val.dem.sum()
    # «línea pequeña» (TAG M3.2 §4.3.11): menos de 150 pasajeros/h observados. El dato es diario: se usa la parte
    # observada aplicada al total de subidas del modelo en la hora (sección 7)
    val["obs_h_equiv"] = val["obs_%"] / 100 * val.subidas_h.sum()
    val["pequena"] = val.obs_h_equiv < 150
    val["dif_rel_%"] = 100 * (val["mod_%"] - val["obs_%"]) / val["obs_%"]
    val["ok"] = val["dif_rel_%"].abs() < 25
    val.to_csv(OUT / "06_detalle_pasajeros_linea.csv", index=False, encoding="utf-8-sig")
    g = val[~val.pequena]
    p = 100 * g.ok.mean()
    filas = [fila("G-V1", "parte de cada línea en las subidas (líneas de >= 150 pas/h)", "sí", len(g), f"{p:.0f} %",
                  ">= 95 %", p >= 95, g["mod_%"].corr(g["obs_%"], method="spearman"),
                  f"{int(val.pequena.sum())} líneas pequeñas se informan sin criterio")]
    tram = val.set_index("linea_esc0").loc["4000", "mod_%"]
    filas.append(fila("G-V2", "parte del tranvía en las subidas", "sí", 1, f"{tram:.1f} %", "4.6 – 6.2 %",
                      4.6 <= tram <= 6.2, None, "Observado 5.4 % (Escenario 0)"))
    top = OUT.parent.parent / "optimizacion" / "subidas_por_parada" / "contraste_top10.csv"
    t = pd.read_csv(top)
    sp = t.puesto_2023.corr(t.mejor_puesto_modelo, method="spearman")
    filas.append(fila("G-V3", "10 paradas con más validaciones 2023 (descriptivo)", "sí", len(t),
                      f"mediana del puesto en el modelo {t.mejor_puesto_modelo.median():.0f}", "descriptivo (§4.3.11)",
                      None, sp, "Dato anual; solo posiciones. Requiere haber corrido 07_subidas_por_parada.py hoy."))
    filas.append(fila("G-V4", "total de pasajeros", "—", 0, "sin factor hora pico/día", "< 5 %", False, None,
                      "Validación faltante: falta un factor oficial de hora pico a día (D6)."))
    filas.append(fila("G-V5", "pasajeros sobre líneas de corte", "—", 0, "sin datos", "< 15 % en 95 %", False, None,
                      "Validación faltante: no hay conteos a bordo ni de subidas por corredor (D6)."))
    return filas


if __name__ == "__main__":
    parte = "grafo" if "grafo" in sys.argv else "sumo"
    OUT.mkdir(exist_ok=True)
    filas = parte_sumo() if parte == "sumo" else parte_grafo()
    for f in filas:                       # los criterios sin datos no tienen veredicto
        if f["resultado"] in ("sin datos", "sin factor hora pico/día"):
            f["veredicto"], f["cumple"] = "validación faltante", None
        if f["umbral"].startswith("descriptivo"):
            f["veredicto"] = "descriptivo"
    t = pd.DataFrame(filas)
    t.to_csv(OUT / f"06_validacion_{parte}.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
