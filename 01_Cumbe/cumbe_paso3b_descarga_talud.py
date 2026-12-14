"""Paso 3b: dónde descarga el agua de cada tramo y altura real del talud, desde los modelos de elevación (sin campo).

Reemplaza dos datos que iba a tomar la ficha de campo (D1), porque no habrá salidas de campo.

A. DÓNDE DESCARGA EL AGUA
   1. Las vías se unen en cadenas continuas (de cruce a cruce) y se muestrea su perfil cada 2 m en el modelo de 5 m
      (más robusto que el de 0.5 m frente al corrimiento de 5–10 m de OSM; informe del paso 1b).
   2. Crestas = máximos del perfil con prominencia ≥ 0.5 m. Entre dos crestas el agua corre por la vía o la cuneta
      hasta el punto más bajo: ese es el punto de descarga (en el inventario de Cumbe hay solo 5 alcantarillas en
      86 km, así que casi toda el agua sale por los puntos bajos naturales).
   3. Desde cada punto de descarga se sigue la pendiente (D8, modelo de 5 m acondicionado como en el paso 1c) hasta
      una quebrada (la misma red de 0.45 km²) y se mide el largo del recorrido.
   4. Entrega según el largo del recorrido, con las clases de WARSEM (tabla A-10, p. 79 del manual): ≤ 10 m (directo,
      en el cruce) 100 %; ≤ 30.5 m (100 pies) 35 %; ≤ 61 m (200 pies) 10 %; más, 0 %. Coincide con R0742
      (Bowker et al. 2020): el sedimento recorre 20.6 m en promedio y 57.6 m como máximo.
   5. Salida por el costado: desde cada 10 m de vía también se sigue la pendiente. Cada punto de vía entrega lo que
      llega por su punto de descarga si el agua alcanza a correr hasta allí (≤ LMAX m por la vía) y, si no, lo que
      sale por su costado; nunca menos que lo del costado (vías pegadas a la quebrada). LMAX no tiene dato (desfogues
      informales que el inventario no registra): 50, 100, 200 m y sin límite. Sin límite = todo por los puntos bajos.
B. ALTURA DEL TALUD
   Perfiles transversales cada 10 m, ±25 m, cada 0.5 m, en el modelo «de 0.5 m», cuya resolución real es de ~3 m
   (interpolado: los quiebres de pendiente aparecen cada 6 píxeles). La plataforma de la vía es la ventana de 3 m más
   plana a ≤ 12 m del eje de OSM (absorbe el corrimiento), con pendiente ≤ 0.15. El talud de corte va desde la
   plataforma hasta donde el perfil vuelve a juntarse con la ladera natural prolongada (recta de 8–20 m más allá);
   altura = desnivel. Igual hacia abajo para el relleno (informativo). Valor del tramo: mediana de sus perfiles; sin
   plataforma clara queda sin dato y se usa la tabla A-7.

Salida: cumbe_paso3b/ (tramos_descarga_talud.gpkg/.csv, puntos_descarga.gpkg, perfiles_ejemplo.png, mapa_descarga.png,
        resumen.txt)
Uso: py cumbe_paso3b_descarga_talud.py
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

# pysheds 0.5 usa np.in1d, eliminado en numpy 2.4 (igual que en el paso 1c)
if not hasattr(np, "in1d"):
    np.in1d = np.isin
from pysheds.grid import Grid  # noqa: E402
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks
from shapely.geometry import Point
from shapely.ops import linemerge, unary_union
from shapely.strtree import STRtree

BASE = Path(__file__).resolve().parent
OUT = BASE / "cumbe_paso3b"
OUT.mkdir(exist_ok=True)
DAT = BASE / "datos"
PASO, PROM, UMBRAL_KM2 = 2.0, 0.5, 0.45
log = open(OUT / "resumen.txt", "w", encoding="utf-8")


def p(x=""):
    print(x, flush=True)
    log.write(str(x) + "\n")


def entrega(L):
    L = np.asarray(L, float)
    return np.where(L <= 10, 1.0, np.where(L <= 30.5, 0.35, np.where(L <= 61, 0.10, 0.0)))


t = gpd.read_file(BASE / "cumbe_paso1c" / "tramos_v3.gpkg").to_crs(32717).reset_index(drop=True)

# ----------------------------------------------------------------------------- modelo de 5 m y drenaje
DEM5 = DAT / "mdt_cumbe_5m.tif"
grid = Grid.from_raster(str(DEM5))
dem = grid.read_raster(str(DEM5))
cond = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
fd = grid.flowdir(cond)
acc = np.asarray(grid.accumulation(fd))
fdir = np.asarray(fd)
cauce = acc > UMBRAL_KM2 * 1e6 / 25
with rasterio.open(DEM5) as s:
    z5 = s.read(1, masked=True).filled(np.nan).astype(float)
    T5 = s.transform
NF, NC = z5.shape
# D8 de pysheds: N, NE, E, SE, S, SW, W, NW = 64, 128, 1, 2, 4, 8, 16, 32
MOV = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}


def celda(x, y):
    c, f = ~T5 * (x, y)
    return int(f), int(c)


def recorrido(x, y, maximo=1000.0):
    """Largo del camino del agua (m) desde (x, y) hasta la quebrada, siguiendo la pendiente; inf si no llega."""
    f, c = celda(x, y)
    L = 0.0
    for _ in range(400):
        if not (0 <= f < NF and 0 <= c < NC):
            return np.inf
        if cauce[f, c]:
            return L
        d = MOV.get(int(fdir[f, c]))
        if d is None:
            return np.inf
        f, c = f + d[0], c + d[1]
        L += 5.0 * (1.4142 if d[0] and d[1] else 1.0)
        if L > maximo:
            return np.inf
    return np.inf


def z_en(xs, ys):
    c, f = ~T5 * (np.asarray(xs), np.asarray(ys))
    return map_coordinates(z5, [f - 0.5, c - 0.5], order=1, mode="nearest")


# ----------------------------------------------------------------------------- A. perfiles y puntos de descarga
red = linemerge(unary_union(list(t.geometry)))
cadenas = list(red.geoms) if hasattr(red, "geoms") else [red]
arbol = STRtree(list(t.geometry))
LMAX = [50, 100, 200, np.inf]          # largo máximo que el agua corre por la vía antes de salir (sin dato: sensibilidad)
M = {k: [] for k in ["x", "y", "a_salida", "L_salida", "L_costado"]}
salidas = []
for k, g in enumerate(cadenas):
    n = max(int(g.length / PASO), 1) + 1
    d = np.linspace(0, g.length, n)
    pts = [g.interpolate(x) for x in d]
    xs, ys = np.array([q.x for q in pts]), np.array([q.y for q in pts])
    zs = pd.Series(z_en(xs, ys)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    crestas, _ = find_peaks(zs, prominence=PROM)
    bordes = np.r_[0, crestas, n - 1]
    destino = np.zeros(n, int)
    for a, b in zip(bordes[:-1], bordes[1:]):
        destino[a:b + 1] = a + int(np.argmin(zs[a:b + 1]))
    Lsal = {}
    for o in np.unique(destino):
        Lsal[o] = recorrido(xs[o], ys[o])
        salidas.append(dict(cadena=k, x=xs[o], y=ys[o], largo_via_m=(destino == o).sum() * PASO, recorrido_m=Lsal[o],
                            en_extremo=o in (0, n - 1)))
    # agua que sale por el costado: recorrido desde cada 10 m (se repite para las muestras intermedias)
    cada = np.arange(0, n, 5)
    Lc = np.array([recorrido(xs[j], ys[j]) for j in cada])
    M["x"].append(xs); M["y"].append(ys)
    M["a_salida"].append(np.abs(d - d[destino]))
    M["L_salida"].append(np.array([Lsal[o] for o in destino]))
    M["L_costado"].append(Lc[np.minimum(np.arange(n) // 5, len(Lc) - 1)])
M = {k: np.concatenate(v) for k, v in M.items()}
q = arbol.query_nearest([Point(a, b) for a, b in zip(M["x"], M["y"])], return_distance=False)
_, primero = np.unique(q[0], return_index=True)          # en los cruces puede haber empate entre dos tramos
M["tramo"] = q[1][primero]
sal = gpd.GeoDataFrame(salidas, geometry=gpd.points_from_xy([s["x"] for s in salidas], [s["y"] for s in salidas]),
                       crs=32717)
sal["entrega"] = entrega(sal.recorrido_m)

# entrega de cada muestra de vía: lo que llega por su punto de descarga (si el agua alcanza a correr hasta allí) o, si
# no, lo que sale por el costado; nunca menos que lo del costado (vías pegadas a la quebrada)
e_cost = entrega(M["L_costado"])
m = pd.DataFrame({"tramo": M["tramo"], "e_cost": e_cost})
# separación máxima recomendada entre drenes transversales según la pendiente de la vía (Keller y Sherar,
# «Ingeniería de Caminos Rurales», USAID/USFS/IMT 2005, rev. 2008, tabla 7.1, p. 57): es diseño (vía bien drenada)
pend_m = np.abs(t.pendiente_neta_05m.to_numpy()[M["tramo"]])
cortes = [3.5, 6.5, 9.5, 12.5]
TABLA = {"tabla_poco_erosionable": np.array([120, 90, 75, 60, 50]), "tabla_erosionable": np.array([75, 50, 40, 35, 30])}
LIM = {f"{lm:g}": np.full(len(pend_m), lm) for lm in LMAX}
LIM.update({k: v[np.digitize(pend_m, cortes)] for k, v in TABLA.items()})
for k, lim in LIM.items():
    # con drenes cada «lim» m, el agua corre como máximo lim/2 en promedio; se usa lim (el máximo) para no exagerar
    e_sal = np.where(M["a_salida"] <= lim, entrega(M["L_salida"]), 0.0)
    m[f"e_{k}"] = np.maximum(e_sal, e_cost)
gr = m.groupby("tramo")
for k in LIM:
    t[f"f_entrega_L{k}"] = gr[f"e_{k}"].mean().reindex(t.index).fillna(0).to_numpy()
t["f_entrega_costado"] = gr.e_cost.mean().reindex(t.index).fillna(0).to_numpy()
t["f_entrega_cuneta"] = t["f_entrega_Linf"]
t["recorrido_min_m"] = pd.Series(M["L_salida"]).groupby(M["tramo"]).min().reindex(t.index).to_numpy()
t["puntos_descarga"] = gpd.sjoin(sal[["geometry"]], t[["geometry"]].assign(geometry=t.buffer(2)),
                                 predicate="within").groupby("index_right").size().reindex(t.index).fillna(0).astype(int)

# ----------------------------------------------------------------------------- B. talud desde el modelo de 0.5 m
UMB, OFF = 0.3, np.arange(-25, 25.01, 0.5)      # UMB: m de diferencia con la ladera prolongada para dar el talud por terminado
PLANA = 0.15                                     # pendiente transversal máxima de la plataforma (8.5°)


def talud_de_perfil(zp):
    """zp: elevaciones a lo largo de OFF. Devuelve (altura corte, altura relleno, centro de la plataforma).

    El modelo tiene una resolución real de ~3 m (interpolado a 0.5 m), así que un talud casi vertical aparece como una
    cuesta de 3-6 m de ancho. Por eso no se busca una cara empinada: se prolonga la ladera natural (recta ajustada entre
    8 y 20 m más allá del borde de la plataforma) y el talud termina donde el perfil vuelve a juntarse con esa recta
    (diferencia < UMB). Altura del corte = elevación de ese punto - elevación de la plataforma. Sin plataforma clara
    (pendiente > PLANA) devuelve NaN y se usa la tabla A-7."""
    if np.isnan(zp).any():
        return np.nan, np.nan, np.nan
    w = 6
    dentro = np.where(np.abs(OFF[:-w]) + 1.5 <= 12)[0]
    pend = np.abs(zp[dentro + w] - zp[dentro]) / 3.0
    a = dentro[int(np.argmin(pend))]
    if pend.min() > PLANA:
        return np.nan, np.nan, np.nan
    izq, der = a, a + w
    zb = zp[izq:der + 1].mean()
    arriba = 1 if zp[min(der + 20, len(zp) - 1)] - zp[der] > zp[max(izq - 20, 0)] - zp[izq] else -1

    def altura(borde, paso):
        lejos = [j for j in range(len(zp)) if 8 <= paso * (OFF[j] - OFF[borde]) <= 20]
        if len(lejos) < 10:
            return np.nan
        k = np.polyfit(OFF[lejos], zp[lejos], 1)
        j = borde
        while 0 <= j + paso < len(zp) and paso * (OFF[j] - OFF[borde]) < 8:
            j += paso
            if abs(zp[j] - np.polyval(k, OFF[j])) < UMB:
                break
        return zp[j] - zb

    if arriba == 1:
        corte, relleno = altura(der, 1), -altura(izq, -1)
    else:
        corte, relleno = altura(izq, -1), -altura(der, 1)
    return max(corte, 0.0), max(relleno, 0.0), (OFF[izq] + OFF[der]) / 2


ejemplos = []
Hc, Hr, desv = np.full(len(t), np.nan), np.full(len(t), np.nan), np.full(len(t), np.nan)
with rasterio.open(DAT / "mdt_cumbe_05m.tif") as s:
    for i, g in enumerate(t.geometry):
        x0, y0, x1, y1 = g.buffer(30).bounds
        win = from_bounds(x0, y0, x1, y1, s.transform).round_offsets().round_lengths()
        a = s.read(1, window=win, masked=True).filled(np.nan).astype(float)
        Tw = s.window_transform(win)
        res = []
        for x in np.arange(5, max(g.length, 6), 10):
            q0, q1 = g.interpolate(max(x - 2, 0)), g.interpolate(min(x + 2, g.length))
            dx, dy = q1.x - q0.x, q1.y - q0.y
            nrm = np.hypot(dx, dy)
            if nrm == 0:
                continue
            px, py = -dy / nrm, dx / nrm
            c0 = g.interpolate(x)
            X, Y = c0.x + OFF * px, c0.y + OFF * py
            cc, ff = ~Tw * (X, Y)
            zp = map_coordinates(a, [ff - 0.5, cc - 0.5], order=1, mode="constant", cval=np.nan)
            r = talud_de_perfil(zp)
            res.append(r)
            if len(ejemplos) < 400 and x == 5 and i % 50 == 0 and not np.isnan(r[0]):
                ejemplos.append((i, zp, r))
        if res:
            r = np.array(res, float)
            Hc[i], Hr[i], desv[i] = np.nanmedian(r[:, 0]), np.nanmedian(r[:, 1]), np.nanmedian(np.abs(r[:, 2]))
t["H_talud_mdt_m"] = np.round(Hc, 2)
t["H_relleno_mdt_m"] = np.round(Hr, 2)
t["desvio_plataforma_m"] = np.round(desv, 1)

# ----------------------------------------------------------------------------- comparación con el simulador v0
v0 = pd.read_csv(BASE / "cumbe_paso3" / "v0" / "tramos_sedimento.csv")      # v0 congelada, para comparar
t = t.merge(v0[["id_tramo", "f_entrega", "H_talud_m", "pend_ladera_pct"]], on="id_tramo", how="left")
par = t.en_parroquia
p(f"Paso 3b ({pd.Timestamp.today():%d-%m-%Y}). Tramos: {len(t)} (en la parroquia {par.sum()})")
p(f"\nA. PUNTOS DE DESCARGA: {len(sal)} en {len(cadenas)} cadenas de vía; largo de vía que descarga en cada uno: "
  f"mediana {sal.largo_via_m.median():.0f} m (p90 {sal.largo_via_m.quantile(.9):.0f} m)")
p(f"   puntos que llegan a una quebrada: directo (≤ 10 m) {(sal.recorrido_m <= 10).sum()}, ≤ 30.5 m "
  f"{((sal.recorrido_m > 10) & (sal.recorrido_m <= 30.5)).sum()}, ≤ 61 m "
  f"{((sal.recorrido_m > 30.5) & (sal.recorrido_m <= 61)).sum()}, más lejos o nunca {(sal.recorrido_m > 61).sum()}")
tp = t[par]
ent_v0, ent_v1 = tp.f_entrega > 0, tp.f_entrega_cuneta > 0
p(f"   tramos de la parroquia que entregan: v0 (distancia en línea recta) {ent_v0.sum()}; v1 (recorrido desde su punto "
  f"de descarga) {ent_v1.sum()}; en los dos {(ent_v0 & ent_v1).sum()}; solo v0 {(ent_v0 & ~ent_v1).sum()}; "
  f"solo v1 {(~ent_v0 & ent_v1).sum()}")
p(f"   entrega media (ponderada por largo): v0 {np.average(tp.f_entrega, weights=tp.largo_m):.3f}; v1 cuneta "
  f"{np.average(tp.f_entrega_cuneta, weights=tp.largo_m):.3f}; solo por el costado "
  f"{np.average(tp.f_entrega_costado, weights=tp.largo_m):.3f}")
for k in LIM:
    c_ = f"f_entrega_L{k}"
    p(f"   si el agua corre como máximo {k} m por la vía: entregan {(tp[c_] > 0).sum()} tramos; entrega media "
      f"{np.average(tp[c_], weights=tp.largo_m):.3f}")
crit = tp.en_los_3_pasos
p(f"   de los {crit.sum()} críticos: entregan v0 {(crit & ent_v0).sum()}, v1 {(crit & ent_v1).sum()}")
p(f"\nB. TALUD (modelo de 0.5 m): perfiles cada 10 m; plataforma hallada a una mediana de "
  f"{np.nanmedian(tp.desvio_plataforma_m):.1f} m del eje de OSM")
p(f"   altura del talud de corte: mediana {np.nanmedian(tp.H_talud_mdt_m):.2f} m, p75 "
  f"{np.nanpercentile(tp.H_talud_mdt_m, 75):.2f}, p90 {np.nanpercentile(tp.H_talud_mdt_m, 90):.2f}; sin talud "
  f"(< 0.3 m) {(tp.H_talud_mdt_m < 0.3).mean():.0%} de los tramos; sin plataforma clara (queda la tabla A-7) "
  f"{tp.H_talud_mdt_m.isna().sum()} tramos")
p(f"   tabla A-7 de WARSEM (v0): mediana {tp.H_talud_m.median():.2f} m")
for lo, hi in [(0, 15), (15, 30), (30, 60), (60, 1e9)]:
    s_ = tp[(tp.pend_ladera_pct >= lo) & (tp.pend_ladera_pct < hi)]
    if len(s_):
        p(f"   ladera {lo}-{hi if hi < 1e9 else '+'} %: {len(s_)} tramos; tabla A-7 {s_.H_talud_m.median():.2f} m; "
          f"modelo de elevación mediana {np.nanmedian(s_.H_talud_mdt_m):.2f} m (p25–p75 "
          f"{np.nanpercentile(s_.H_talud_mdt_m, 25):.2f}–{np.nanpercentile(s_.H_talud_mdt_m, 75):.2f})")
p(f"   relleno (informativo): mediana {np.nanmedian(tp.H_relleno_mdt_m):.2f} m")

cols = ["id_tramo", "largo_m", "en_parroquia", "en_los_3_pasos", "f_entrega", "f_entrega_cuneta", "f_entrega_costado", "f_entrega_L50", "f_entrega_L100", "f_entrega_L200", "f_entrega_Linf", "f_entrega_Ltabla_poco_erosionable", "f_entrega_Ltabla_erosionable",
        "recorrido_min_m", "puntos_descarga", "H_talud_m", "H_talud_mdt_m", "H_relleno_mdt_m", "desvio_plataforma_m"]
t[cols + ["geometry"]].to_file(OUT / "tramos_descarga_talud.gpkg", driver="GPKG")
t[cols].to_csv(OUT / "tramos_descarga_talud.csv", index=False, encoding="utf-8-sig")
sal.drop(columns=["x", "y"]).to_file(OUT / "puntos_descarga.gpkg", driver="GPKG")

# ----------------------------------------------------------------------------- figuras
fig, axs = plt.subplots(4, 4, figsize=(13, 10), sharex=True)
for ax, (i, zp, (c, r, cen)) in zip(axs.flat, ejemplos[:16]):
    ax.plot(OFF, zp - np.nanmin(zp), color="#333333", lw=1.2)
    ax.axvspan(cen - 1.5, cen + 1.5, color="#f0b400", alpha=0.35)
    ax.axvline(0, color="#888888", lw=0.6, ls=":")
    ax.set_title(f"tramo {t.id_tramo[i]}: corte {c:.1f} m, relleno {r:.1f} m", fontsize=8)
    ax.tick_params(labelsize=7)
fig.supxlabel("Distancia al eje de OSM (m); en amarillo la plataforma hallada")
fig.supylabel("Elevación relativa (m)")
fig.suptitle("Perfiles transversales de ejemplo (modelo de 0.5 m)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "perfiles_ejemplo.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 9))
gpd.read_file(BASE / "cumbe_paso1c" / "cauces_5m.gpkg").to_crs(32717).clip(t.total_bounds).plot(ax=ax, color="#3fa9f5",
                                                                                                 lw=0.6)
t[t.f_entrega_cuneta == 0].plot(ax=ax, color="#cccccc", lw=0.6)
t[t.f_entrega_cuneta > 0].plot(ax=ax, column="f_entrega_cuneta", cmap="Reds", vmin=0, vmax=1, lw=2)
ss = sal[sal.entrega > 0]
ax.scatter(ss.geometry.x, ss.geometry.y, s=8, color="#b0368f", zorder=4, label="Punto de descarga que llega a la quebrada")
ax.legend(fontsize=7, loc="lower right"); ax.set_axis_off()
ax.set_title("Cumbe: tramos cuya agua llega a una quebrada (rojo, más oscuro = más entrega)\n"
             "según el recorrido desde su punto de descarga (modelo de 5 m)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "mapa_descarga.png", dpi=150); plt.close(fig)
log.close()
