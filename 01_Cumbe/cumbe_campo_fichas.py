"""Ficha de campo y mapa de los 93 tramos críticos de Cumbe (los críticos en los tres pasos: 1, 1b y 1c),
más los 15 caminos de tierra que más sedimento entregan según el simulador v0 (cumbe_paso3/tramos_sedimento.csv).

Agrupa los tramos de 100 m que se tocan en «sitios» de visita, reparte los sitios en días de campo
y ordena la visita de cada día por cercanía. Produce:
  - mapa_sitios.pdf / .png   mapa general con los sitios numerados por día
  - fichas_campo.pdf         instrucciones + una ficha por sitio (foto aérea, datos de escritorio y casillas)
  - sitios.csv               índice de sitios (día, orden, tramos, coordenadas)
  - registro_campo.csv       plantilla para pasar a limpio lo anotado: una fila por tramo
  - sitios.kml               puntos de los sitios para el teléfono (Google Earth, OruxMaps, Maps.me)

Datos de la Prefectura del Azuay que se usan: inventario vial 2026 (superficie, estado y mantenimiento de los tramos que
caen sobre él, a 15 m) y la mina de lastre de Tañiloma (datos/minas_lastre_gpa.csv). La muestra de lastre se toma solo
en unos 8 sitios elegidos con una regla fija (ver «sitios con muestra»), más 2–3 en la mina si la Prefectura no tiene ensayos.

Entrada: datos/InventarioVial_GADPA2026/, datos/minas_lastre_gpa.csv, cumbe_paso1c/tramos_v3.gpkg, cumbe_paso1c/cauces_5m.gpkg, cumbe_paso1/cumbe_paso1.gpkg (límite),
         datos/ortofoto_cumbe_03m.tif
Salida:  01_Cumbe/cumbe_campo/
Uso:     py cumbe_campo_fichas.py [dias=5]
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from rasterio.windows import from_bounds
from sklearn.cluster import KMeans

BASE = Path(__file__).resolve().parent
OUT = BASE / "cumbe_campo"
OUT.mkdir(exist_ok=True)
DIAS = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("dias=")), 5))
UNION_M = 25          # tramos a menos de 25 m entre sí forman un sitio
VENTANA_M = 140       # media anchura mínima de la foto de cada ficha
COLOR_DIA = ["#2a6fdb", "#e07b00", "#1a9e5a", "#b0368f", "#7a5c00", "#00838f"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})

# ---------------------------------------------------------------- datos
t = gpd.read_file(BASE / "cumbe_paso1c" / "tramos_v3.gpkg").to_crs(32717)
# 93 críticos de los pasos 1–1c + los 15 caminos de tierra que más entregan según el simulador v0 (paso 3) y no son críticos
N_TIERRA = 15
sim = pd.read_csv(BASE / "cumbe_paso3" / "tramos_sedimento.csv", encoding="utf-8-sig")
extra = sim[(sim.superficie_modelo == "TIERRA") & ~sim.en_los_3_pasos & (sim.entregado_kg > 0)].nlargest(N_TIERRA, "entregado_kg")
t["motivo"] = np.where(t.en_los_3_pasos, "crítico (pasos 1–1c)",
                       np.where(t.id_tramo.isin(extra.id_tramo), "tierra, simulador v0", ""))
t = t[t.motivo != ""].copy()
cauces = gpd.read_file(BASE / "cumbe_paso1c" / "cauces_5m.gpkg").to_crs(32717)
limite = gpd.read_file(BASE / "cumbe_paso1" / "cumbe_paso1.gpkg", layer="limite").to_crs(32717)
todos = gpd.read_file(BASE / "cumbe_paso1c" / "tramos_v3.gpkg").to_crs(32717)
ORTO = rasterio.open(BASE / "datos" / "ortofoto_cumbe_03m.tif")
assert len(t) == 93 + N_TIERRA, len(t)
N_CRIT = int((t.motivo == "crítico (pasos 1–1c)").sum())
inv = gpd.read_file(BASE / "datos" / "InventarioVial_GADPA2026" / "InventarioVial_GADPA2026_l"
                    / "InventarioVial_GADPA2026_l.shp").to_crs(32717)
t = gpd.sjoin_nearest(t, inv[["tipo_super", "estado_sup", "conservaci", "ancho_supe", "geometry"]], how="left",
                      max_distance=15).drop(columns="index_right")
t = t[~t.index.duplicated()]
t = t.rename(columns={"tipo_super": "inv_superficie", "estado_sup": "inv_estado", "conservaci": "inv_mantenimiento",
                      "ancho_supe": "inv_ancho_m"})
minas = pd.read_csv(BASE / "datos" / "minas_lastre_gpa.csv")
minas = gpd.GeoDataFrame(minas, geometry=gpd.points_from_xy(minas.lon, minas.lat), crs=4326).to_crs(32717)
TANILOMA = minas[minas.mina == "Tañiloma"].geometry.iloc[0]

# ---------------------------------------------------------------- sitios
zonas = gpd.GeoDataFrame(geometry=list(t.buffer(UNION_M / 2).union_all().geoms), crs=32717)
t["zona"] = gpd.sjoin(t.assign(geometry=t.representative_point()), zonas, predicate="within").index_right
cent = t.dissolve("zona").geometry.centroid
xy = np.c_[cent.x, cent.y]
# k-medias con cupo: cada día recibe como máximo ceil(sitios / días) sitios, para repartir el trabajo parejo
centros = KMeans(DIAS, n_init=20, random_state=1).fit(xy).cluster_centers_
cupo = int(np.ceil(len(xy) / DIAS))
for _ in range(50):
    dist = np.hypot(xy[:, None, 0] - centros[None, :, 0], xy[:, None, 1] - centros[None, :, 1])
    dia_de, libres = -np.ones(len(xy), int), [cupo] * DIAS
    for i, d in sorted(np.ndindex(dist.shape), key=lambda ij: dist[ij]):
        if dia_de[i] < 0 and libres[d] > 0:
            dia_de[i] = d; libres[d] -= 1
    nuevos = np.array([xy[dia_de == d].mean(0) for d in range(DIAS)])
    if np.allclose(nuevos, centros):
        break
    centros = nuevos
# días numerados de norte a sur; dentro de cada día, recorrido por el vecino más cercano desde el sitio más al norte
orden_dias = np.argsort([-xy[dia_de == d, 1].mean() for d in range(DIAS)])
def largo_ruta(r):
    return sum(np.hypot(*(xy[a] - xy[b])) for a, b in zip(r[:-1], r[1:]))


def ruta(idx):
    """Recorrido abierto: vecino más cercano desde el sitio más al norte y luego mejora 2-opt."""
    idx = list(idx)
    r = [max(idx, key=lambda i: xy[i, 1])]
    idx.remove(r[0])
    while idx:
        sig = min(idx, key=lambda i: np.hypot(*(xy[i] - xy[r[-1]])))
        r.append(sig); idx.remove(sig)
    mejora = True
    while mejora:
        mejora = False
        for i in range(1, len(r) - 1):
            for j in range(i + 1, len(r)):
                nueva = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                if largo_ruta(nueva) < largo_ruta(r) - 1e-6:
                    r, mejora = nueva, True
    return r


filas, n = [], 0
for nd, d in enumerate(orden_dias, start=1):
    for actual in ruta(np.where(dia_de == d)[0]):
        n += 1
        filas.append({"zona": cent.index[actual], "sitio": f"S{n:02d}", "dia": nd})
s = pd.DataFrame(filas)
t = t.merge(s, on="zona")
sitios = t.dissolve("sitio", aggfunc={"dia": "first"}).reset_index()
sitios["n_tramos"] = t.groupby("sitio").size().values
sitios["tramos"] = t.groupby("sitio").id_tramo.apply(lambda v: ", ".join(map(str, sorted(v)))).values
sitios["largo_m"] = t.groupby("sitio").largo_m.sum().values
p = sitios.geometry.centroid
ll = gpd.GeoSeries(p, crs=32717).to_crs(4326)
sitios["este"], sitios["norte"] = p.x.round(0), p.y.round(0)
sitios["lat"], sitios["lon"] = ll.y.round(6), ll.x.round(6)
sitios["inv_estado"] = t.groupby("sitio").inv_estado.agg(lambda v: v.mode().iloc[0] if v.notna().any() else "").values
sitios["dist_mina_km"] = (sitios.geometry.centroid.distance(TANILOMA) / 1000).round(1)

# ---------------------------------------------------------------- sitios con muestra (regla fija, antes de ir)
# 1) en cada día, el sitio más largo que está sobre el inventario (para comparar el material con su estado);
# 2) completar hasta tener al menos un sitio BUENO, uno REGULAR y uno MALO según el inventario, y dos fuera de él
#    (caminos que la Prefectura no mantiene); en cada caso, el más largo que falte.
elegidos = []
for d in range(1, DIAS + 1):
    c = sitios[(sitios.dia == d) & (sitios.inv_estado != "")]
    if len(c):
        elegidos.append(c.sort_values(["largo_m", "sitio"], ascending=[False, True]).sitio.iloc[0])
for cond, n_min in [("BUENO", 1), ("REGULAR", 1), ("MALO", 1), ("", 2)]:
    while (sitios[sitios.sitio.isin(elegidos)].inv_estado == cond).sum() < n_min:
        c = sitios[(sitios.inv_estado == cond) & ~sitios.sitio.isin(elegidos)]
        elegidos.append(c.sort_values(["largo_m", "sitio"], ascending=[False, True]).sitio.iloc[0])
sitios["muestra"] = sitios.sitio.isin(elegidos)

# ---------------------------------------------------------------- tablas
sitios.drop(columns="geometry").to_csv(OUT / "sitios.csv", index=False, encoding="utf-8-sig")
CAMPOS = ["superficie_campo", "ancho_calzada_m", "pendiente_clinometro_pct", "bombeo", "cuneta_tipo", "cuneta_estado",
          "alcantarillas_n", "salidas_agua_n", "talud_corte_alto_m", "talud_cobertura_pct", "surcos_cm",
          "material_suelto", "finos_visual", "llega_a_quebrada", "tipo_punto_descarga", "talud_material", "descarga_lat", "descarga_lon", "dist_descarga_quebrada_m",
          "erosion_cuneta", "carcavas", "sedimento_en_quebrada", "agua_turbia", "vehiculos_livianos_15min",
          "vehiculos_pesados_15min", "origen_lastre_vecinos", "ultima_reposicion_lastre", "muestra_lastre", "osm_desplazado_m", "fotos", "observaciones"]
reg = t.sort_values(["sitio", "id_tramo"])[["sitio", "dia", "id_tramo", "motivo", "name", "highway", "superficie_v2", "largo_m",
                                            "pendiente_neta_05m", "dist_cauce_5m", "cruce_cauce_5m", "dist_drenaje_05m",
                                            "inv_superficie", "inv_estado", "inv_mantenimiento", "inv_ancho_m"]]
reg.insert(2, "sitio_con_muestra", reg.sitio.isin(elegidos))
reg = reg.rename(columns={"name": "nombre_osm", "highway": "tipo_osm", "superficie_v2": "superficie_escritorio",
                          "pendiente_neta_05m": "pendiente_escritorio_pct", "dist_cauce_5m": "dist_quebrada_m",
                          "cruce_cauce_5m": "cruza_quebrada", "dist_drenaje_05m": "dist_drenaje_fino_m"})
for c in CAMPOS:
    reg[c] = ""
reg.to_csv(OUT / "registro_campo.csv", index=False, encoding="utf-8-sig")

with open(OUT / "sitios.kml", "w", encoding="utf-8") as f:
    f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            "<name>Cumbe: tramos críticos</name>\n")
    for r in sitios.itertuples():
        f.write(f"<Placemark><name>{r.sitio} (día {r.dia}){' MUESTRA' if r.muestra else ''}</name><description>Tramos {r.tramos}; {r.largo_m:.0f} m"
                f"</description><Point><coordinates>{r.lon},{r.lat},0</coordinates></Point></Placemark>\n")
    for r in t.to_crs(4326).itertuples():
        c = " ".join(f"{x:.6f},{y:.6f},0" for x, y in r.geometry.coords)
        f.write(f"<Placemark><name>tramo {r.id_tramo}</name><LineString><coordinates>{c}</coordinates>"
                "</LineString></Placemark>\n")
    for r in minas.to_crs(4326).itertuples():
        f.write(f"<Placemark><name>Mina {r.mina}</name><description>Mina de lastre de la Prefectura</description>"
                f"<Point><coordinates>{r.lon},{r.lat},0</coordinates></Point></Placemark>\n")
    f.write("</Document></kml>\n")


def foto(ax, x0, y0, x1, y1, nivel=None):
    """Pinta la ortofoto en el recuadro (usa las vistas reducidas del archivo cuando el recuadro es grande)."""
    ancho_px = 900
    w = from_bounds(x0, y0, x1, y1, ORTO.transform)
    esc = max(1, int(w.width / ancho_px))
    im = ORTO.read([1, 2, 3], window=w, out_shape=(3, max(1, int(w.height / esc)), max(1, int(w.width / esc))),
                   boundless=True, fill_value=255)
    ax.imshow(np.moveaxis(im, 0, -1), extent=(x0, x1, y0, y1), zorder=0)


def barra(ax, x0, y0, largo, txt):
    ax.add_patch(Rectangle((x0, y0), largo, largo * 0.06, color="white", ec="black", lw=0.6, zorder=6))
    ax.add_patch(Rectangle((x0, y0), largo / 2, largo * 0.06, color="black", zorder=7))
    ax.text(x0 + largo / 2, y0 + largo * 0.1, txt, ha="center", va="bottom", fontsize=6.5, zorder=7,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))


# ---------------------------------------------------------------- mapa general
fig, ax = plt.subplots(figsize=(8.27, 11.69))
x0, y0, x1, y1 = limite.total_bounds
x1 = min(x1, ORTO.bounds.right - 300)   # la ortofoto no cubre el extremo este de la parroquia
pad = 300
foto(ax, x0 - pad, y0 - pad, x1 + pad, y1 + pad)
ax.imshow(np.ones((2, 2, 3)), extent=(x0 - pad, x1 + pad, y0 - pad, y1 + pad), alpha=0.35, zorder=1)
limite.boundary.plot(ax=ax, color="black", lw=1.2, ls="--", zorder=2)
cauces.plot(ax=ax, color="#1f78b4", lw=0.6, zorder=3)
todos[todos.en_parroquia].plot(ax=ax, color="#666666", lw=0.4, zorder=3)
puestas = list(zip(sitios.este, sitios.norte))   # los puntos de los sitios también ocupan lugar
for d in range(1, DIAS + 1):
    sd = sitios[sitios.dia == d]
    t[t.dia == d].plot(ax=ax, color=COLOR_DIA[d - 1], lw=3, zorder=4)
    ax.plot(sd.este, sd.norte, color=COLOR_DIA[d - 1], lw=0.8, ls=":", zorder=4)
    for r in sd.itertuples():
        # elige, entre cuatro posiciones, la que deja la etiqueta más lejos de las ya puestas (1 punto ≈ 25 m)
        opciones = [(5, 3, "left"), (-5, -9, "right"), (5, -9, "left"), (-5, 3, "right")]
        def holgura(o):
            cx_ = r.este + (o[0] + (12 if o[2] == "left" else -12)) * 25
            cy_ = r.norte + (o[1] + 4) * 25
            return min([np.hypot(cx_ - a_, cy_ - b_) for a_, b_ in puestas] + [1e9])
        dx, dy, ha = max(opciones, key=holgura)
        puestas.append((r.este + (dx + (12 if ha == "left" else -12)) * 25, r.norte + (dy + 4) * 25))
        ax.annotate(r.sitio[1:], (r.este, r.norte), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha=ha,
                    weight="bold", color="black", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=COLOR_DIA[d - 1], lw=0.8))
sm = sitios[sitios.muestra]
ax.scatter(sm.este, sm.norte, marker="*", s=170, color="gold", edgecolor="black", lw=0.7, zorder=6)
# la mina de Tañiloma queda fuera del recuadro, al norte: se marca en el borde con su distancia
mx, my = TANILOMA.x, TANILOMA.y
bx, by = min(max(mx, x0), x1), min(my, y1 + pad * 0.6)
ax.scatter([bx], [by], marker="^", s=90, color="#8c510a", edgecolor="black", lw=0.7, zorder=6)
ax.annotate(f"Mina de lastre Tañiloma (Prefectura)\n{(my - by) / 1000:.1f} km más al norte del borde",
            (bx, by), xytext=(10, -14), textcoords="offset points", fontsize=7, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8c510a", lw=0.8))
ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
barra(ax, x0, y0 - pad * 0.7, 2000, "2 km")
ax.annotate("N", xy=(x1, y1), xytext=(x1, y1 - 900), ha="center", fontsize=11, weight="bold",
            arrowprops=dict(arrowstyle="-|>", color="black"))
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COLOR_DIA[d - 1], lw=3,
            label=f"Día {d}: {(sitios.dia == d).sum()} sitios, {int(sitios[sitios.dia == d].largo_m.sum()) / 1000:.1f} km")
     for d in range(1, DIAS + 1)]
h += [Line2D([], [], marker="*", ls="", ms=11, mfc="gold", mec="black", label=f"Sitio con muestra de lastre ({len(sm)})"),
      Line2D([], [], marker="^", ls="", ms=8, mfc="#8c510a", mec="black", label="Mina de lastre de la Prefectura"),
      Line2D([], [], color="#1f78b4", lw=0.8, label="Quebradas (MDT 5 m)"),
      Line2D([], [], color="#666666", lw=0.6, label="Otras vías (OSM)"),
      Line2D([], [], color="black", lw=1.2, ls="--", label="Límite parroquial")]
ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=0.92)
ax.set_title(f"Cumbe: {len(sitios)} sitios de visita: {N_CRIT} tramos críticos + {N_TIERRA} de tierra ({t.largo_m.sum() / 1000:.1f} km)\n"
             "Número = orden de visita; la línea punteada une los sitios de cada día", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "mapa_sitios.pdf"); fig.savefig(OUT / "mapa_sitios.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- fichas
OPC = {  # pregunta: opciones con casilla
    "¿El agua de la vía llega a la quebrada?": ["directo", "por cuneta / alcantarilla", "por cárcava", "no llega", "no se sabe"],
    "Dónde descarga el agua de la vía": ["punto bajo (llega de dos lados)", "tramo en pendiente", "tramo plano"],
    "Material del talud de corte": ["suelo", "roca", "mixto", "no hay talud"],
    "Cuneta": ["no hay", "de tierra", "revestida"],
    "Estado de la cuneta": ["limpia", "con sedimento", "obstruida", "erosionada"],
    "Surcos o cárcavas en la vía": ["no", "surcos < 5 cm", "surcos ≥ 5 cm", "cárcava"],
    "Sedimento depositado en la quebrada": ["no", "poco", "mucho"],
    "Agua de la quebrada": ["seca", "clara", "turbia"],
    "Uso de la vía": ["fincas / casas", "volquetas / mina", "ganado", "paso a otra zona"],
}


def casillas(fig, x, y, pregunta, opciones, ancho=0.86):
    fig.text(x, y, pregunta, fontsize=7.2, weight="bold", va="center")
    xx = x + 0.30
    for o in opciones:
        fig.text(xx, y, "☐ " + o, fontsize=7, va="center")
        xx += 0.035 + 0.0072 * len(o)


def linea(fig, x, y, etiqueta, largo=0.86):
    fig.text(x, y, etiqueta, fontsize=7.2, weight="bold", va="center")
    fig.add_artist(Line2D([x + 0.30, x + largo], [y - 0.006, y - 0.006], color="#999999", lw=0.5,
                          transform=fig.transFigure))


def instrucciones(pdf):
    fig = plt.figure(figsize=(8.27, 11.69))
    txt = [
        ("Cumbe: ficha de campo de los tramos críticos", 13, "bold"),
        (f"{len(sitios)} sitios, {len(t)} tramos de 100 m ({t.largo_m.sum() / 1000:.1f} km), en {DIAS} días. {N_CRIT} tramos son críticos en los tres\n"
         "cálculos de escritorio: lastre, pendiente > 8 % y a menos de 100 m de una quebrada. El mapa general está en mapa_sitios.pdf.\n"
         f"Los otros {N_TIERRA} (marcados con †) son caminos de tierra que, según el simulador v0 (paso 3), entregan mucho sedimento a\n"
         "las quebradas: revisar si de verdad son de tierra y si el agua llega a la quebrada.", 8, None),
        ("", 6, None),
        ("Qué llevar", 10, "bold"),
        ("Teléfono con GPS y sitios.kml cargado · cinta métrica de 30 m · clinómetro o app de pendiente · regla de 30 cm ·\n"
         "fundas y marcador para muestras de lastre (≈ 1 kg cada una) · pala pequeña · esta ficha y lápiz · cámara.", 8, None),
        ("", 6, None),
        ("Cómo llenar cada ficha", 10, "bold"),
        ("1. Llegar al centro del sitio (coordenadas en la cabecera). La foto aérea muestra los tramos en rojo con su número y las\n"
         "    quebradas en azul. La línea roja viene de OpenStreetMap y puede estar corrida 5–10 m del camino real: anotar cuánto.\n"
         "2. Recorrer el sitio a pie siguiendo el agua: desde la vía, por la cuneta o la ladera, hasta donde llega. Lo más importante\n"
         "    es saber si el agua (y el sedimento) de la vía llega a la quebrada y por dónde. Marcar con GPS el punto de descarga.\n"
         "3. Llenar una fila de la tabla por cada tramo. Medir el ancho con cinta, la pendiente con clinómetro (en el centro del\n"
         "    tramo, a lo largo de la vía), la altura del talud de corte y el porcentaje de él cubierto por vegetación.\n"
         "4. Contar los vehículos que pasan durante 15 minutos en uno de los sitios de cada día (livianos y pesados por separado).\n"
         f"5. Muestra de lastre solo en los {len(elegidos)} sitios marcados con ★ (≈ 1 kg de la capa de rodadura, en el centro de la\n"
         "    vía; anotar sitio y tramo en la funda). En todos los sitios, preguntar a los vecinos de dónde viene el lastre y cuándo\n"
         "    lo pusieron por última vez. Si la Prefectura no tiene ensayos de la mina de Tañiloma, tomar 2–3 muestras allí.\n"
         "6. Tomar al menos 3 fotos por sitio (vía, cuneta, descarga) y anotar sus números.", 8, None),
        ("", 6, None),
        ("Qué significa cada casilla", 10, "bold"),
        ("Superficie: L lastre · T tierra · E empedrado · P pavimento.   Bombeo: la vía es más alta al centro que a los lados\n"
         "(sí · no · invertido = el agua corre por el centro).   Material suelto sobre la vía: 0 nada · 1 poco · 2 mucho.\n"
         "Finos (vista y tacto): B bajo, grava limpia · M medio · A alto, barro o polvo que mancha la mano.\n"
         "Surcos: profundidad máxima de los canales que el agua abrió sobre la vía, en cm.\n"
         "Salidas de agua: zanjas o desvíos que sacan el agua de la vía o de la cuneta hacia la ladera.\n"
         "Punto bajo: donde la vía baja y vuelve a subir, y el agua llega de los dos lados. En la literatura, el agua que sale\n"
         "por un punto bajo casi siempre llega a la quebrada. Talud de corte: la pared de tierra o roca que queda junto a la vía\n"
         "del lado del cerro; puede aportar más sedimento que la vía misma, por eso se anotan su altura, su vegetación y su material.", 8, None),
        ("", 6, None),
        ("Datos de escritorio de la cabecera", 10, "bold"),
        ("Pendiente: calculada con el modelo de elevación de 0.5 m (paso 1b). Distancia a la quebrada: a la red de quebradas del\n"
         "modelo de 5 m (paso 1c). Drenaje fino: zanjas y cárcavas del modelo de 0.5 m. Superficie: según OSM o según la foto aérea.\n"
         "Pendientes muy altas (> 30 %) pueden venir del corrimiento de OSM: comprobarlas con el clinómetro.\n"
         "Inventario GPA: superficie y estado según el inventario vial 2026 de la Prefectura del Azuay (levantado sobre todo en 2017);\n"
         "«no está» = camino que la Prefectura no inventaría. Comprobar en el sitio si la superficie y el estado siguen igual.\n"
         f"Sitios con muestra, elegidos antes de ir con una regla fija: en cada día, el sitio más largo que está en el inventario;\n"
         "luego se completa hasta tener al menos uno bueno, uno regular y uno malo según el inventario, y dos fuera de él.", 8, None),
        ("", 6, None),
        ("Después del campo", 10, "bold"),
        ("Pasar lo anotado a registro_campo.csv (una fila por tramo, ya trae los datos de escritorio).", 8, None),
    ]
    y = 0.95
    for s_, size, w in txt:
        fig.text(0.07, y, s_, fontsize=size, weight=w, va="top")
        y -= size * 1.45 * (s_.count("\n") + 1) / (11.69 * 72) + (0.006 if w else 0.004)
    pdf.savefig(fig); plt.close(fig)

    # índice de sitios
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.96, "Índice de sitios (orden de visita)", fontsize=11, weight="bold")
    cols = ["Sitio", "Día", "Tramos", "m", "Latitud", "Longitud", "Muestra"]
    xs = [0.07, 0.13, 0.17, 0.57, 0.63, 0.74, 0.86]
    y = 0.935
    for c, x in zip(cols, xs):
        fig.text(x, y, c, weight="bold", fontsize=7.5)
    for r in sitios.itertuples():
        y -= 0.0165
        for v, x in zip([r.sitio, r.dia, r.tramos, int(r.largo_m), f"{r.lat:.5f}", f"{r.lon:.5f}",
                         "★ sí" if r.muestra else ""], xs):
            fig.text(x, y, str(v), fontsize=7.2, color=COLOR_DIA[r.dia - 1] if x == xs[1] else "black")
    pdf.savefig(fig); plt.close(fig)


def ficha(pdf, r):
    tr = t[t.sitio == r.sitio].sort_values("id_tramo")
    fig = plt.figure(figsize=(8.27, 11.69))
    c = COLOR_DIA[r.dia - 1]
    fig.add_artist(Rectangle((0.05, 0.945), 0.90, 0.035, color=c, transform=fig.transFigure))
    fig.text(0.065, 0.962, f"Sitio {r.sitio}  ·  Día {r.dia}", fontsize=13, weight="bold", color="white", va="center")
    fig.text(0.94, 0.962, f"{r.n_tramos} tramo(s), {r.largo_m:.0f} m", fontsize=9, color="white", va="center", ha="right")
    fig.text(0.05, 0.93, f"Centro: {r.lat:.5f}, {r.lon:.5f}   (UTM 17S: {r.este:.0f} E, {r.norte:.0f} N)", fontsize=8)
    if r.muestra:
        fig.text(0.95, 0.93, "★ TOMAR MUESTRA DE LASTRE", fontsize=8.5, weight="bold", ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.3", fc="gold", ec="black", lw=0.6))
    linea(fig, 0.05, 0.912, "Fecha, hora, quién", largo=0.95)

    # foto aérea
    ax = fig.add_axes([0.05, 0.52, 0.46, 0.37])
    bx0, by0, bx1, by1 = tr.total_bounds
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    m = max(VENTANA_M, (bx1 - bx0) / 2 + 40, (by1 - by0) / 2 + 40)
    foto(ax, cx - m, cy - m, cx + m, cy + m)
    cauces.clip((cx - m, cy - m, cx + m, cy + m)).plot(ax=ax, color="#3fa9f5", lw=2, zorder=3)
    otros = todos.clip((cx - m, cy - m, cx + m, cy + m))
    otros.plot(ax=ax, color="white", lw=0.7, alpha=0.7, zorder=3)
    tr.plot(ax=ax, color="red", lw=3, zorder=4)
    for q in tr.itertuples():
        pt = q.geometry.interpolate(0.5, normalized=True)
        ax.annotate(str(q.id_tramo), (pt.x, pt.y), xytext=(5, 5), textcoords="offset points", fontsize=7, weight="bold",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="red", lw=0.7))
    ax.set_xlim(cx - m, cx + m); ax.set_ylim(cy - m, cy + m)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.set_xlabel(""); ax.set_ylabel("")
    largo = 50 if m < 200 else 100
    barra(ax, cx - m * 0.92, cy - m * 0.92, largo, f"{largo} m")
    ax.text(cx + m * 0.9, cy + m * 0.86, "N ↑", ha="right", fontsize=9, weight="bold", zorder=7,
            bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))

    # datos de escritorio
    fig.text(0.54, 0.885, "Datos de escritorio", fontsize=9, weight="bold")
    hdr = ["Tramo", "Sup. foto/OSM", "Invent. GPA", "Pend.%", "Quebr.m", "Dren.m"]
    xs = [0.54, 0.585, 0.695, 0.80, 0.85, 0.905]
    abrev = {"LASTRE": "lastre", "TIERRA": "tierra", "PAVIMENTO FLEXIBLE": "pavim."}
    y = 0.865
    for h_, x in zip(hdr, xs):
        fig.text(x, y, h_, fontsize=6.8, weight="bold")
    for q in tr.itertuples():
        y -= 0.016
        sup = q.superficie_v2.replace("lastre ", "lastre ")
        invt = (f"{abrev.get(q.inv_superficie, q.inv_superficie)}, {str(q.inv_estado).lower()}"
                if isinstance(q.inv_superficie, str) else "no está")
        vals = [f"{q.id_tramo}†" if q.motivo.startswith("tierra") else q.id_tramo, sup, invt, f"{q.pendiente_neta_05m:.0f}",
                ("cruza" if q.cruce_cauce_5m else f"{q.dist_cauce_5m:.0f}"), f"{q.dist_drenaje_05m:.0f}"]
        for v, x in zip(vals, xs):
            fig.text(x, y, str(v), fontsize=6.8, color="#b00000" if (x == xs[3] and q.pendiente_neta_05m > 30) else "black")
    nombres = sorted({n for n in tr.name.dropna()})
    if (tr.motivo != "crítico (pasos 1–1c)").any():
        y -= 0.018
        fig.text(0.54, y, "† Camino de tierra añadido por el simulador v0: comprobar la superficie", fontsize=6.6,
                 style="italic")
    y -= 0.022
    fig.text(0.54, y, ("Nombre en OSM: " + ", ".join(nombres)) if nombres else "Sin nombre en OSM", fontsize=6.8)
    mant = sorted({m_.lower() for m_ in tr.inv_mantenimiento.dropna() if m_ != "-"})
    if mant:
        y -= 0.016
        fig.text(0.54, y, "Mantenimiento según el inventario: " + ", ".join(mant), fontsize=6.8)
    y -= 0.016
    fig.text(0.54, y, f"Mina de lastre más cercana: Tañiloma, a {r.dist_mina_km:.0f} km", fontsize=6.8)
    y -= 0.03
    fig.text(0.54, y, "Notas rápidas / croquis del recorrido del agua", fontsize=7.2, weight="bold")
    fig.add_artist(Rectangle((0.54, 0.525), 0.41, y - 0.535, fill=False, ec="#999999", lw=0.5, transform=fig.transFigure))

    # preguntas del sitio
    y = 0.495
    PASO = 0.019 if len(tr) <= 4 else 0.0165   # sitios con muchos tramos: preguntas más juntas
    fig.text(0.05, y, "A. Recorrido del agua y erosión (todo el sitio)", fontsize=9, weight="bold"); y -= 0.022
    for k, v in OPC.items():
        casillas(fig, 0.05, y, k, v); y -= PASO
    linea(fig, 0.05, y, "Punto de descarga (GPS)", largo=0.55)
    linea(fig, 0.57, y, "a la quebrada:", largo=0.40); fig.text(0.92, y, "m", fontsize=7.2, va="center"); y -= PASO
    linea(fig, 0.05, y, "Alcantarillas (n.º y estado)", largo=0.55)
    linea(fig, 0.57, y, "Salidas de agua n.º", largo=0.40); y -= PASO
    linea(fig, 0.05, y, "Vehículos en 15 min", largo=0.55)
    fig.text(0.355, y + 0.004, "livianos ___ pesados ___ hora ___", fontsize=6.6, va="center")
    linea(fig, 0.57, y, "OSM corrido del camino", largo=0.40); fig.text(0.92, y, "m", fontsize=7.2, va="center"); y -= PASO
    casillas(fig, 0.05, y, "Origen del lastre (vecinos)", ["Tañiloma", "otra mina", "del mismo lugar", "no saben"])
    y -= PASO
    linea(fig, 0.05, y, "Última vez que pusieron lastre", largo=0.55)
    fig.text(0.355, y + 0.004, "año ______", fontsize=6.6, va="center")
    linea(fig, 0.57, y, "Fotos n.º", largo=0.40); y -= PASO
    if r.muestra:
        linea(fig, 0.05, y, "★ Muestra de lastre", largo=0.95)
        fig.text(0.355, y + 0.004, "tramo ______   código en la funda ______   profundidad ____ cm", fontsize=6.6,
                 va="center")
        y -= 0.03
    else:
        y -= 0.012

    # tabla por tramo
    fig.text(0.05, y, "B. Por tramo", fontsize=9, weight="bold"); y -= 0.008
    cols = ["Tramo", "Superf.\nL T E P", "Ancho\nm", "Pend.\n%", "Bombeo\nsí/no/inv", "Cuneta\nlado/estado",
            "Talud corte\nalto m / veg %", "Surcos\ncm", "Suelto\n0 1 2", "Finos\nB M A"]
    ws = [0.06, 0.09, 0.07, 0.07, 0.09, 0.11, 0.13, 0.07, 0.07, 0.07]
    filas_tab = max(len(tr), 3)
    alto_h = 0.03
    alto_f = max(0.017, min(0.026, (y - alto_h - 0.10) / filas_tab))   # filas legibles; el resto para observaciones
    x = 0.05
    for cname, w in zip(cols, ws):
        fig.add_artist(Rectangle((x, y - alto_h), w, alto_h, fc="#eeeeee", ec="#777777", lw=0.5, transform=fig.transFigure))
        fig.text(x + w / 2, y - alto_h / 2, cname, fontsize=6.3, ha="center", va="center", weight="bold")
        for i in range(filas_tab):
            yy = y - alto_h - (i + 1) * alto_f
            fig.add_artist(Rectangle((x, yy), w, alto_f, fill=False, ec="#777777", lw=0.5, transform=fig.transFigure))
            if cname == "Tramo" and i < len(tr):
                fig.text(x + w / 2, yy + alto_f / 2, str(tr.id_tramo.iloc[i]), fontsize=7.5, ha="center", va="center",
                         weight="bold")
        x += w
    y = y - alto_h - filas_tab * alto_f - 0.018
    fig.text(0.05, y, "Observaciones" + (" (usar el recuadro de notas de arriba o el reverso)" if y < 0.06 else ""),
             fontsize=7.2, weight="bold")
    if y > 0.06:
        fig.add_artist(Rectangle((0.05, 0.025), 0.90, y - 0.035, fill=False, ec="#999999", lw=0.5, transform=fig.transFigure))
    pdf.savefig(fig); plt.close(fig)


from matplotlib.lines import Line2D  # noqa: E402  (usada en linea())
with PdfPages(OUT / "fichas_campo.pdf") as pdf:
    instrucciones(pdf)
    for r in sitios.itertuples():
        ficha(pdf, r)

print(f"{len(sitios)} sitios en {DIAS} días:",
      ", ".join(f"día {d}: {(sitios.dia == d).sum()} sitios / {sitios[sitios.dia == d].largo_m.sum() / 1000:.1f} km"
                for d in range(1, DIAS + 1)))
print("máx. tramos por sitio:", sitios.n_tramos.max(), "| salidas en", OUT)
