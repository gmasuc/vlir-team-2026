"""Cumbe: contraste de las fuentes de datos entre sí (OSM, ortofoto, inventario vial GADPA, cauces).

Objetivo: documentar, con números reproducibles, cuánto coinciden las fuentes que usa el simulador. Es una
descripción (concordancia y kappa de Cohen), no un ajuste: ningún valor del simulador cambia con este programa.

  A. Superficie: estimación de los pasos 1 y 1b (etiqueta de OSM o, sin ella, clasificación de la ortofoto)
     frente al inventario vial de la Prefectura del Azuay 2026 (tramos a ≤ 15 m del inventario).
  B. Clasificador de la ortofoto: acierto en validación cruzada por bloques de 1 km (paso 1b).
  C. Cobertura del inventario: qué parte de la red toma superficie y ancho del inventario.
  D. Quebradas: red calculada a 5 m (paso 1c) frente a los ríos 1:50 000 del material de CAMF.
  E. Lluvia: serie de la estación M418 usada por el simulador.
Salida: cumbe_validacion/ (resumen.txt, superficie_confusion.csv)
Uso: py cumbe_validacion_fuentes.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

B = Path(__file__).resolve().parent
OUT = B / "cumbe_validacion"
OUT.mkdir(exist_ok=True)
lin = ["Contraste de fuentes, caso Cumbe", ""]


def kappa(tab):
    n = tab.values.sum()
    po = np.trace(tab.values) / n
    pe = (tab.sum(0).values * tab.sum(1).values).sum() / n ** 2
    return po, (po - pe) / (1 - pe)


# ------------------------------------------------------------------ A. superficie frente al inventario
t = gpd.read_file(B / "cumbe_paso1b" / "tramos_v2.gpkg").to_crs(32717)
t = t[t.en_parroquia].copy()
inv = gpd.read_file(B / "datos" / "InventarioVial_GADPA2026" / "InventarioVial_GADPA2026_l"
                    / "InventarioVial_GADPA2026_l.shp").to_crs(32717)
tj = gpd.sjoin_nearest(t, inv[["tipo_super", "ancho_supe", "geometry"]], how="left", max_distance=15)
tj = tj[~tj.index.duplicated()]
con = tj[tj.tipo_super.notna()].copy()
con["inventario"] = np.where(con.tipo_super.str.startswith("PAVIMENTO"), "pavimentada", "sin pavimentar")
con["estimacion"] = np.where(con.superficie_v2.str.startswith("pavimentada"), "pavimentada", "sin pavimentar")
con["origen"] = np.where(con.superficie_v2.str.contains("OSM"), "OSM", "ortofoto")
tab = pd.crosstab(con.estimacion, con.inventario, values=con.largo_m / 1000, aggfunc="sum").fillna(0)
tab.to_csv(OUT / "superficie_confusion.csv", encoding="utf-8-sig")
po, k = kappa(tab)
lin += ["A. SUPERFICIE: pasos 1 y 1b frente al inventario vial GADPA 2026 (tramos a ≤ 15 m)",
        f"   tramos comparados: {len(con)} de {len(t)} ({con.largo_m.sum() / 1000:.1f} km de {t.largo_m.sum() / 1000:.1f} km)",
        "   km por clase (filas: estimación; columnas: inventario):", *("     " + l for l in tab.round(1).to_string().splitlines()),
        f"   coincidencia por km: {po:.0%}; kappa de Cohen: {k:.2f}"]
for o, d in con.groupby("origen"):
    ok = (d.estimacion == d.inventario)
    lin.append(f"   según el origen de la estimación, {o}: {len(d)} tramos, coincide {np.average(ok, weights=d.largo_m):.0%} de los km")
inv_lt = con[con.inventario == "sin pavimentar"]
lin.append(f"   inventario sin pavimentar: lastre {inv_lt.largo_m[inv_lt.tipo_super.isin(['LASTRE', 'EMPEDRADO'])].sum() / 1000:.1f} km, "
           f"tierra {inv_lt.largo_m[inv_lt.tipo_super == 'TIERRA'].sum() / 1000:.1f} km")
lin.append("")
# A2. tramos que el paso 1 dio por pavimentados SIN etiqueta de superficie en OSM (solo por el tipo de vía)
sin_tag = tj.surface.isna() & tj.superficie_v2.eq("pavimentada u otra (OSM)")
a2 = tj[sin_tag]
contra = a2[(a2.prob_lastre >= 0.5) & a2.tipo_super.isin(["LASTRE", "TIERRA", "EMPEDRADO"])]
sim = pd.read_csv(B / "cumbe_paso3" / "tramos_sedimento.csv").set_index("id_tramo")
x = sim.loc[sim.index.intersection(contra.id_tramo)]
n_pav = int((x.superficie_modelo == "PAVIMENTO").sum())
lin += ["A2. TRAMOS DADOS POR PAVIMENTADOS SOLO POR EL TIPO DE VÍA (sin etiqueta de superficie en OSM)",
        f"   {len(a2)} tramos ({a2.largo_m.sum() / 1000:.1f} km); de ellos, la ortofoto (prob. ≥ 0.5) y el inventario dicen lastre o tierra: "
        f"{len(contra)} tramos ({contra.largo_m.sum() / 1000:.1f} km)",
        "   por nombre: " + "; ".join(f"{n} {v:.1f} km" for n, v in
                                    contra.groupby(contra.name.fillna("sin nombre")).largo_m.sum().div(1000).sort_values(ascending=False).items()),
        f"   en el simulador actual siguen como pavimento: {n_pav} de {len(x)}"
        + ("  (corregido con la decisión D4)" if n_pav == 0 else ""), ""]

# ------------------------------------------------------------------ B. clasificador de la ortofoto
v = pd.read_csv(B / "cumbe_paso1b" / "validacion_superficie.csv")
pred = (v.prob_lastre_cv >= 0.5).astype(int)
tb = pd.crosstab(pred, v.real_lastre)
po_b, k_b = kappa(tb)
lin += ["B. CLASIFICADOR DE LA ORTOFOTO (validación cruzada por bloques de 1 km, tramos con etiqueta de OSM)",
        f"   tramos: {len(v)} (lastre según OSM {int(v.real_lastre.sum())}, pavimentados {int((1 - v.real_lastre).sum())})",
        f"   acierto: {po_b:.0%}; kappa {k_b:.2f}; lastre bien reconocido {((pred == 1) & (v.real_lastre == 1)).sum() / v.real_lastre.sum():.0%}; "
        f"pavimento bien reconocido {((pred == 0) & (v.real_lastre == 0)).sum() / (1 - v.real_lastre).sum():.0%}", ""]

# ------------------------------------------------------------------ C. cobertura del inventario en el simulador
s = pd.read_csv(B / "cumbe_paso3" / "tramos_sedimento.csv")
anch = pd.to_numeric(tj.ancho_supe, errors="coerce")
con_ancho = ((anch > 1) & (anch < 15))
lin += ["C. INVENTARIO EN EL SIMULADOR",
        f"   tramos con superficie del inventario: {tj.tipo_super.notna().sum()} de {len(tj)} "
        f"({tj.largo_m[tj.tipo_super.notna()].sum() / 1000:.1f} km)",
        f"   tramos con ancho del inventario: {con_ancho.sum()} (mediana {anch[con_ancho].median():.1f} m); el resto usa 5 m",
        f"   de los 425 que entregan: con superficie del inventario {s.id_tramo[s.entregado_kg > 0].isin(tj.id_tramo[tj.tipo_super.notna()]).sum()}",
        f"   de los 93 críticos: sobre el inventario {s[s.en_los_3_pasos].id_tramo.isin(tj.id_tramo[tj.tipo_super.notna()]).sum()}", ""]

# ------------------------------------------------------------------ D. quebradas
cau = gpd.read_file(B / "cumbe_paso1c" / "cauces_5m.gpkg").to_crs(32717)
rios = gpd.read_file(B / "datos_originales" / "cumbe_exportado" / "Shapefiles" / "Rios_50k.shp").to_crs(32717)
zona = gpd.GeoSeries([t.unary_union.convex_hull], crs=32717)
cau_z, rios_z = cau.clip(zona), rios.clip(zona)
lc, lr = cau_z.length.sum() / 1000, rios_z.length.sum() / 1000
lin += ["D. QUEBRADAS: red calculada a 5 m (paso 1c, umbral 0.45 km²) frente a ríos 1:50 000 (CAMF), en la zona de las vías",
        f"   km de red: calculada {lc:.1f}; 1:50 000 {lr:.1f}"]
for tol in [25, 50, 100]:
    a = rios_z.intersection(cau_z.unary_union.buffer(tol)).length.sum() / 1000
    b = cau_z.intersection(rios_z.unary_union.buffer(tol)).length.sum() / 1000
    lin.append(f"   a ≤ {tol} m: {a / lr:.0%} de los ríos 1:50 000 tienen un cauce calculado cerca; "
               f"{b / lc:.0%} de los cauces calculados tienen un río 1:50 000 cerca")
d_rio = s.dist_cauce_5m
lin.append("")

# ------------------------------------------------------------------ E. lluvia
ll = pd.read_excel(B / "datos_originales" / "cumbe_exportado" / "Cumbe data" / "CUMBE_Daily_Rainfall.xlsx",
                   sheet_name="CUMBE_Daily_Rainfall", header=5)
ll["p"] = pd.to_numeric(ll.M418, errors="coerce")
an = ll.groupby("Year").p.agg(["sum", "count"])
comp = an[an["count"] >= 350]["sum"]
lin += ["E. LLUVIA (estación M418, INAMHI, serie diaria del material de CAMF)",
        f"   años con datos: {int(an.index.min())}–{int(an.index.max())}; años casi completos (≥ 350 días): {len(comp)}",
        f"   lluvia anual: media {comp.mean():.0f} mm; cuartiles {comp.quantile(.25):.0f}–{comp.quantile(.75):.0f}; "
        f"mínimo {comp.min():.0f}, máximo {comp.max():.0f}"]

(OUT / "resumen.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
print("\n".join(lin))
