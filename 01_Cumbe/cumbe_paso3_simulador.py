"""Paso 3, v1: simulador de sedimento por tramo de vía en Cumbe (decisión C1 de registro_decisiones_cumbe.md).
v1 (14-12-2026) = v0 + entrega por el recorrido desde el punto de descarga, estado actual sin desfogues (C6, C9).
Los resultados de la v0 quedan en cumbe_paso3/v0/ (opción entrega=v0 los rehace allí).

Estructura y valores de WARSEM (Dubé, Megahan y McCalmon 2004, Washington Road Surface Erosion Model, apéndice A;
páginas del PDF en referencias/modelos_vias/Dube_2004_WARSEM_manual.pdf):

  calzada y cuneta = B0 · f_superficie · f_tráfico · L · W · f_pendiente · f_lluvia · f_entrega       (ec. 2, p. 70)
  talud de corte   = B0 · f_cobertura · L · H_talud · f_lluvia · f_entrega                            (ec. 3, p. 70)
  total            = (calzada + talud) · f_edad                                                       (ec. 1, p. 70)

  B0           tasa geológica: 1, 2 o 5 t/acre/año (tabla A-1, p. 71) → × 0.2242 = kg/m²/año
  f_superficie asfalto 0.03, grava 0.2, grava gastada o con finos 0.5, tierra 1, tierra con surcos 2 (tabla A-3, p. 72)
  f_tráfico    ocasional 1, liviano 2, moderado 10, moderado-pesado 50 (tabla A-5, p. 75–76)
  f_pendiente  (S / 7.5 %)^n, n = 2 en WARSEM (ec. 4, p. 76; Luce y Black 1999), con tope 2.5 como la tabla A-6 (p. 76);
               R0872 (Masumian 2017) da × 1.6–2.4 sobre 20 % frente a menos, coherente con un tope
  H_talud      según la pendiente de la ladera: 0–15 % → 2.5 pies, 15–30 % → 5, 30–60 % → 10, > 60 % → 25 (tabla A-7, p. 77)
  f_cobertura  cobertura del talud, valor por defecto 70 % → 0.2014 (tabla A-8, p. 80)
  f_lluvia     0.016 · (lluvia anual en pulgadas)^1.5 (ec. 7, p. 81); Cumbe: estación M418, 1964–2011
  f_entrega    cruza la quebrada 100 %, a ≤ 100 pies (30.5 m) 35 %, a ≤ 200 pies (61 m) 10 %, más lejos 0 (tabla A-10, p. 85),
               medido sobre el recorrido del agua desde el punto de descarga del tramo (paso 3b; C6). Estado actual: vía
               sin desfogues (C9); la sensibilidad llega hasta drenes según Keller y Sherar, tabla 7.1 (L1).
               Opción entrega=v0: distancia en línea recta, como en la v0.
  f_edad       1 a largo plazo (tabla A-11, p. 86); el perfilado sube el sedimento × 3.6 (Wald 1975, citado en p. 74)

Los valores de Cumbe que todavía no se han medido (tráfico, cobertura y altura del talud, calidad del lastre, ancho)
toman un valor central provisional, y la sensibilidad los recorre en su rango. Las mediciones de campo y las trampas
de sedimento (C2) los reemplazan.

Entrada: cumbe_paso1c/tramos_v3.gpkg, cumbe_paso3b/tramos_descarga_talud.csv, datos/mdt_cumbe_5m.tif,
         inventario vial GPA 2026, lluvia M418
Salida:  cumbe_paso3/  (tramos_sedimento.gpkg/.csv, sensibilidad.csv, resumen.txt, mapa_sedimento.png)
Uso:     py cumbe_paso3_simulador.py [n=2000] [entrega=c9|v0]
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
N = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("n=")), 2000))
ENTREGA_MODO = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("entrega=")), "c9")   # c9 (defecto) o v0
VERSION = "v0" if ENTREGA_MODO == "v0" else "v1.1"
OUT = BASE / "cumbe_paso3" / ("v0" if VERSION == "v0" else "")
OUT.mkdir(exist_ok=True, parents=True)
T_ACRE_A_KG_M2 = 907.185 / 4046.86          # 1 t corta/acre = 0.2242 kg/m²
PIE = 0.3048

# ------------------------------------------------------------------ datos
t = gpd.read_file(BASE / "cumbe_paso1c" / "tramos_v3.gpkg").to_crs(32717)
t = t[t.en_parroquia].copy()
inv = gpd.read_file(BASE / "datos" / "InventarioVial_GADPA2026" / "InventarioVial_GADPA2026_l"
                    / "InventarioVial_GADPA2026_l.shp").to_crs(32717)
t = gpd.sjoin_nearest(t, inv[["tipo_super", "ancho_supe", "geometry"]], how="left", max_distance=15)
t = t[~t.index.duplicated()].drop(columns="index_right")

lluvia = pd.read_excel(BASE / "datos_originales" / "cumbe_exportado" / "Cumbe data" / "CUMBE_Daily_Rainfall.xlsx",
                       sheet_name="CUMBE_Daily_Rainfall", header=5)
lluvia["p"] = pd.to_numeric(lluvia.M418, errors="coerce")
anual = lluvia.groupby("Year").p.agg(["sum", "count"])
anual = anual[anual["count"] >= 350]["sum"]             # solo años casi completos
P_MM, P_Q1, P_Q3 = anual.mean(), anual.quantile(0.25), anual.quantile(0.75)


def f_lluvia(p_mm):
    return 0.016 * (p_mm / 25.4) ** 1.5


# pendiente de la ladera junto a la vía (anillo de 5 a 30 m), para la altura del talud (tabla A-7)
with rasterio.open(BASE / "datos" / "mdt_cumbe_5m.tif") as mdt:
    z = mdt.read(1, masked=True).astype(float)
    gy, gx = np.gradient(z.filled(np.nan), mdt.res[1], mdt.res[0])
    pend = np.hypot(gx, gy) * 100
    perfil = mdt.profile
perfil.update(dtype="float32", count=1, nodata=np.nan)
with rasterio.MemoryFile() as mf:
    with mf.open(**perfil) as r:
        r.write(pend.astype("float32"), 1)
        anillos = t.geometry.buffer(30).difference(t.geometry.buffer(5))
        lad = []
        for g in anillos:
            try:
                a, _ = mask(r, [g], crop=True, nodata=np.nan)
                lad.append(np.nanmedian(a))
            except ValueError:
                lad.append(np.nan)
t["pend_ladera_pct"] = lad
t["H_talud_m"] = PIE * pd.cut(t.pend_ladera_pct.fillna(0), [-1, 15, 30, 60, 1e9], labels=[2.5, 5, 10, 25]).astype(float)

# superficie: inventario GPA si lo tiene; si no, la clasificación de los pasos 1b y 1c
# (si OSM o la foto dicen pavimentada, manda eso: el inventario a 15 m puede tomar un camino vecino)
# D4 (15-12-2026): «pavimentada u otra (OSM)» sin etiqueta de superficie en OSM salía solo del tipo de vía; en esos
# tramos manda el inventario y, sin inventario, la ortofoto (prob_lastre ≥ 0.5 → lastre). Ver cumbe_validacion_fuentes.py (A2)
sin_tag = t.superficie_v2.eq("pavimentada u otra (OSM)") & t.surface.isna()
pav = t.superficie_v2.str.startswith("pavimentada") & ~sin_tag
pav_sin_tag = sin_tag & t.tipo_super.isna() & (t.prob_lastre < 0.5)
sup = np.where(pav | pav_sin_tag, "PAVIMENTO", np.where(t.tipo_super.notna(), t.tipo_super.astype(str), "LASTRE"))
t["superficie_modelo"] = pd.Series(sup, index=t.index).replace({"PAVIMENTO FLEXIBLE": "PAVIMENTO",
                                                                "PAVIMENTO RIGIDO": "PAVIMENTO", "EMPEDRADO": "LASTRE"})
# ancho de calzada + cuneta: inventario + 1 m de cuneta; sin dato, 5 m (tabla A-5: 15–18 pies en vías de poco uso)
anch = pd.to_numeric(t.ancho_supe, errors="coerce")
t["W_m"] = np.where((anch > 1) & (anch < 15), anch + 1, 5.0)
# tráfico provisional por tipo de vía de OSM (sin conteos todavía)
CLASE_TRAF = {"track": "ocasional", "path": "ocasional", "service": "ocasional", "residential": "liviano",
              "unclassified": "liviano", "tertiary": "moderado", "secondary": "moderado", "primary": "moderado",
              "trunk": "moderado"}
t["trafico"] = t.highway.map(CLASE_TRAF).fillna("liviano")

# entrega v0: distancia en línea recta a la quebrada (tabla A-10); se guarda para comparar
ENTREGA_V0 = np.where(t.cruce_cauce_5m, 1.0, np.where(t.dist_cauce_5m <= 100 * PIE, 0.35,
                                                      np.where(t.dist_cauce_5m <= 200 * PIE, 0.10, 0.0)))
t["f_entrega_v0"] = ENTREGA_V0
# entrega C6/C9 (por defecto): recorrido del agua desde el punto de descarga (paso 3b). Estado actual = vía sin desfogues
# (ENT_SIN); cota inferior = vía con drenes según Keller y Sherar, tabla 7.1 (ENT_TAB, media de las dos columnas de suelo)
if ENTREGA_MODO == "v0":
    ENT_SIN = ENT_TAB = ENTREGA_V0
else:
    e3b = pd.read_csv(BASE / "cumbe_paso3b" / "tramos_descarga_talud.csv").set_index("id_tramo")
    ENT_SIN = e3b.f_entrega_Linf.reindex(t.id_tramo).fillna(0).to_numpy()
    ENT_TAB = (0.5 * (e3b.f_entrega_Ltabla_poco_erosionable + e3b.f_entrega_Ltabla_erosionable)
               ).reindex(t.id_tramo).fillna(0).to_numpy()
t["f_entrega_tabla"] = ENT_TAB
ENTREGA = ENT_SIN
GULLY = (ENTREGA == 0) & (t.dist_drenaje_05m <= 10)    # cárcava o zanja junto a la vía (paso 1b)


# ------------------------------------------------------------------ modelo
CENTRAL = dict(geo=2.0, lluvia_mm=P_MM, grava=0.2, tierra=1.0, traf_liviano=2.0, traf_moderado=10.0, n=2.0,
               tope_pend=2.5, cobertura=0.2014, escala_talud=1.0, edad=1.0, carcavas=0.0, ancho_escala=1.0,
               drenaje_actual=0.0)
RANGO = dict(  # (mín, máx) y forma: «log» = uniforme en logaritmo
    geo=(1, 5, "log"), lluvia_mm=(P_Q1, P_Q3, "lin"), grava=(0.2, 0.5, "lin"), tierra=(1, 2, "lin"),
    traf_liviano=(1, 10, "log"), traf_moderado=(2, 50, "log"), n=(1, 2, "lin"), tope_pend=(2.5, 30, "log"), cobertura=(0.1023, 0.885, "log"),
    escala_talud=(0.5, 2, "log"), edad=(1, 3.6, "log"), carcavas=(0, 0.10, "lin"), ancho_escala=(0.8, 1.2, "lin"),
    drenaje_actual=(0, 1, "lin"))
FUENTE = dict(geo="tabla A-1", lluvia_mm="M418, cuartiles 1964–2011", grava="tabla A-3: grava a grava gastada",
              tierra="tabla A-3: tierra a tierra con surcos", traf_liviano="tabla A-5: ocasional a moderado",
              traf_moderado="tabla A-5: liviano a moderado-pesado", n="ec. 4 y respaldo (1 a 2)", tope_pend="tabla A-6 (2.5) a sin tope práctico (30)",
              cobertura="tabla A-8: 90–100 % a 0–10 %", escala_talud="tabla A-7 × 0.5 a × 2 (sin medir)",
              edad="tabla A-11 y Wald 1975 (perfilado × 3.6)", carcavas="supuesto: entrega por cárcava 0–10 %",
              ancho_escala="± 20 % del ancho",
              drenaje_actual="C9: 0 = vía sin desfogues (inventario) a 1 = drenes según Keller y Sherar, tabla 7.1")


def simular(p, detalle=False):
    B0 = p["geo"] * T_ACRE_A_KG_M2
    fs = np.select([t.superficie_modelo == "PAVIMENTO", t.superficie_modelo == "TIERRA"], [0.03, p["tierra"]], p["grava"])
    ft = np.select([t.trafico == "ocasional", t.trafico == "moderado"], [1.0, p["traf_moderado"]], p["traf_liviano"])
    S = t.pendiente_neta_05m.clip(lower=0.5).to_numpy()
    fp = np.minimum((S / 7.5) ** p["n"], p["tope_pend"])   # WARSEM opera con tope 2.5 (tabla A-6)
    fl = f_lluvia(p["lluvia_mm"])
    ent = (1 - p["drenaje_actual"]) * ENT_SIN + p["drenaje_actual"] * ENT_TAB + GULLY * p["carcavas"]
    L = t.largo_m.to_numpy()
    calzada = B0 * fs * ft * L * t.W_m.to_numpy() * p["ancho_escala"] * fp * fl * p["edad"]
    talud = B0 * p["cobertura"] * L * t.H_talud_m.to_numpy() * p["escala_talud"] * fl * p["edad"]
    prod = calzada + talud
    if detalle:
        return dict(calzada_kg=calzada, talud_kg=talud, producido_kg=prod, entregado_kg=prod * ent, f_entrega=ent)
    return prod * ent


cen = simular(CENTRAL, detalle=True)
for k, v in cen.items():
    t[k] = v
crit = t.en_los_3_pasos.to_numpy()

# ------------------------------------------------------------------ sensibilidad (Monte Carlo + regresión en logaritmos)
rng = np.random.default_rng(2026)
muestras, tot_red, tot_crit, rho, top = [], [], [], [], []
N_GUARDAR = 200        # combinaciones que se guardan por tramo para la robustez del optimizador (paso 4)
guard_calz, guard_tal, guard_pc, guard_pt = [], [], [], []
BASE_ENT = ENTREGA > 0
top20_c = set(np.argsort(-cen["entregado_kg"])[:20])
for _ in range(N):
    p = {}
    for k, (a, b, forma) in RANGO.items():
        p[k] = float(np.exp(rng.uniform(np.log(a), np.log(b))) if forma == "log" else rng.uniform(a, b))
    e = simular(p)
    if len(guard_calz) < N_GUARDAR:
        d_ = simular(p, detalle=True)
        guard_calz.append(d_["calzada_kg"] * d_["f_entrega"]); guard_tal.append(d_["talud_kg"] * d_["f_entrega"])
        guard_pc.append(d_["calzada_kg"]); guard_pt.append(d_["talud_kg"])      # producido, para otras reglas de entrega
    muestras.append(p); tot_red.append(e.sum()); tot_crit.append(e[crit].sum())
    rho.append(spearmanr(e[BASE_ENT], cen["entregado_kg"][BASE_ENT]).statistic)   # mismos tramos: los que entregan con la entrega central
    top.append(len(top20_c & set(np.argsort(-e)[:20])) / 20)
M = pd.DataFrame(muestras)
X = np.log(M.where(M > 0, 1e-3))
X = (X - X.mean()) / X.std()
sens = []
for nombre, y in [("total entregado (red)", np.log(tot_red)), ("orden de los tramos (Spearman)", np.array(rho))]:
    yz = (y - y.mean()) / y.std()
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X.to_numpy()], yz, rcond=None)
    r2 = 1 - ((yz - np.c_[np.ones(len(X)), X.to_numpy()] @ coef) ** 2).sum() / (yz ** 2).sum()
    for k, c in zip(X.columns, coef[1:]):
        sens.append(dict(salida=nombre, factor=k, coef_estandarizado=c, aporte_varianza=c ** 2, fuente_rango=FUENTE[k],
                         r2_modelo_lineal=r2))
np.savez_compressed(OUT / "muestras_sensibilidad.npz", id_tramo=t.id_tramo.to_numpy(), calzada_entregada=np.array(guard_calz),
                    talud_entregado=np.array(guard_tal), calzada_producida=np.array(guard_pc),
                    talud_producido=np.array(guard_pt), parametros=pd.DataFrame(muestras[:N_GUARDAR]).to_records(index=False))
sens = pd.DataFrame(sens).sort_values(["salida", "aporte_varianza"], ascending=[True, False])
sens.to_csv(OUT / "sensibilidad.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ salidas
cols = ["id_tramo", "name", "highway", "superficie_modelo", "trafico", "largo_m", "W_m", "pendiente_neta_05m",
        "pend_ladera_pct", "H_talud_m", "dist_cauce_5m", "cruce_cauce_5m", "f_entrega", "f_entrega_v0", "f_entrega_tabla",
        "calzada_kg", "talud_kg",
        "producido_kg", "entregado_kg", "en_los_3_pasos"]
t[cols + ["geometry"]].to_file(OUT / "tramos_sedimento.gpkg", driver="GPKG")
t[cols].sort_values("entregado_kg", ascending=False).to_csv(OUT / "tramos_sedimento.csv", index=False, encoding="utf-8-sig")

q = lambda v: np.percentile(v, [5, 50, 95])
ent = t.entregado_kg
n_ent = (ent > 0).sum()
lin = [f"Simulador de sedimento de vías, Cumbe, {VERSION} ({pd.Timestamp.today():%d-%m-%Y}); {len(t)} tramos en la parroquia, "
       f"{t.largo_m.sum() / 1000:.1f} km",
       f"Lluvia M418: media {P_MM:.0f} mm/año ({len(anual)} años completos; cuartiles {P_Q1:.0f}–{P_Q3:.0f}); "
       f"f_lluvia = {f_lluvia(P_MM):.2f}",
       "", "VALORES CENTRALES",
       f"  Producido en toda la red: {t.producido_kg.sum() / 1000:.0f} t/año "
       f"(calzada {t.calzada_kg.sum() / 1000:.0f}, talud {t.talud_kg.sum() / 1000:.0f})",
       f"  Producido por m² de calzada en vías de lastre: "
       f"{(t.producido_kg / (t.largo_m * t.W_m))[t.superficie_modelo == 'LASTRE'].median():.2f} kg/m²/año (mediana)",
       f"  Entregado a las quebradas: {ent.sum() / 1000:.1f} t/año desde {n_ent} tramos "
       f"({t[ent > 0].largo_m.sum() / 1000:.1f} km)",
       f"  Los 93 tramos críticos entregan {ent[crit].sum() / 1000:.1f} t/año "
       f"({ent[crit].sum() / ent.sum():.0%} del total)",
       f"  Los 20 tramos que más entregan dan el {ent.nlargest(20).sum() / ent.sum():.0%} del total",
       f"  El talud da el {t.talud_kg[ent > 0].sum() / t.producido_kg[ent > 0].sum():.0%} de lo producido en los tramos que entregan",
       "", f"SENSIBILIDAD ({N} combinaciones de los rangos de la literatura)",
       f"  Total entregado (red): {q(tot_red)[0] / 1000:.1f} / {q(tot_red)[1] / 1000:.1f} / {q(tot_red)[2] / 1000:.1f} t/año "
       "(percentiles 5 / 50 / 95)",
       f"  Orden de los tramos frente al central: Spearman {q(rho)[0]:.2f} / {q(rho)[1]:.2f} / {q(rho)[2]:.2f}",
       f"  De los 20 tramos que más entregan siguen entre los 20 primeros: {q(top)[0]:.0%} / {q(top)[1]:.0%} / {q(top)[2]:.0%}",
       ""]
for nombre in sens.salida.unique():
    s = sens[sens.salida == nombre]
    lin.append(f"  Qué pesa en «{nombre}» (aporte a la varianza; R² del ajuste lineal {s.r2_modelo_lineal.iloc[0]:.2f}):")
    lin += [f"    {r.factor:<14} {r.aporte_varianza:5.2f}   ({r.fuente_rango})" for r in s.head(6).itertuples()]
(OUT / "resumen.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
print("\n".join(lin))

# mapa
fig, ax = plt.subplots(figsize=(8, 9))
t.plot(ax=ax, color="#cccccc", lw=0.5)
e = t[t.entregado_kg > 0].sort_values("entregado_kg")
clases = pd.qcut(e.entregado_kg, 5)
colores = plt.get_cmap("YlOrRd")(np.linspace(0.25, 1, 5))
from matplotlib.lines import Line2D
for i, (c, g) in enumerate(e.groupby(clases, observed=True)):
    g.plot(ax=ax, color=colores[i], lw=2.2)
ax.legend([Line2D([], [], color=colores[i], lw=3) for i in range(5)],
          [f"{c.left:.0f}–{c.right:.0f}" for c in clases.cat.categories], title="kg/año entregados", fontsize=7,
          title_fontsize=8, loc="lower right")
t[crit].plot(ax=ax, color="none", edgecolor="black", lw=0.4)
gpd.read_file(BASE / "cumbe_paso1c" / "cauces_5m.gpkg").to_crs(32717).clip(t.total_bounds).plot(ax=ax, color="#3fa9f5", lw=0.5)
ax.set_axis_off()
ax.set_title(f"Cumbe: sedimento que llega a las quebradas por tramo de vía ({VERSION}, valores centrales de WARSEM)\n"
             "Gris: tramos que no entregan. Solo sirve para ordenar tramos; el total se calibra con trampas.", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "mapa_sedimento.png", dpi=150); plt.close(fig)
