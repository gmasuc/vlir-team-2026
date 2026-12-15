"""Informe interactivo del caso Cumbe (para Pedro): un solo HTML que se abre sin internet.

Lee las salidas de los pasos 1 a 4 y las incrusta (datos en JSON, imágenes en base64). No calcula nada
nuevo salvo reordenar resultados; la calculadora del simulador reproduce la ecuación de
cumbe_paso3_simulador.py y comprueba en vivo que da lo mismo que el simulador.
Uso: py informe_cumbe/construir_informe.py  →  informe_cumbe/informe_cumbe.html
"""
from pathlib import Path
import base64, io, json, re
import numpy as np
import pandas as pd
import geopandas as gpd
from PIL import Image

B = Path(__file__).resolve().parent.parent
OUT = B / "informe_cumbe" / "informe_cumbe.html"

# ------------------------------------------------------------------ mapa base (coordenadas SVG)
g = gpd.read_file(B / "cumbe_paso3" / "tramos_sedimento.gpkg")
x0, y0, x1, y1 = g.total_bounds
pad = 150
x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
W_SVG = 900
esc = W_SVG / (x1 - x0)
H_SVG = round((y1 - y0) * esc)


def ruta(geom, tol):
    geom = geom.simplify(tol)
    partes = getattr(geom, "geoms", [geom])
    s = []
    for p in partes:
        c = np.asarray(p.coords)[:, :2]
        xs, ys = (c[:, 0] - x0) * esc, (y1 - c[:, 1]) * esc
        s.append("M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(xs, ys)))
    return "".join(s)


T_ACRE = 907.185 / 4046.86
B0 = 2.0 * T_ACRE
fs = np.select([g.superficie_modelo == "PAVIMENTO", g.superficie_modelo == "TIERRA"], [0.03, 1.0], 0.2)
ft = np.select([g.trafico == "ocasional", g.trafico == "moderado"], [1.0, 10.0], 2.0)
S = g.pendiente_neta_05m.clip(lower=0.5)
fp = np.minimum((S / 7.5) ** 2, 2.5)
fl_central = float(np.median(g.calzada_kg / (B0 * fs * ft * g.largo_m * g.W_m * fp)))
P_MM = 25.4 * (fl_central / 0.016) ** (2 / 3)

tr = []
for r in g.itertuples():
    tr.append(dict(i=int(r.id_tramo), d=ruta(r.geometry, 2), n=r.name or "", h=r.highway, s=r.superficie_modelo,
                   t=r.trafico, L=round(r.largo_m, 1), W=round(r.W_m, 2), S=round(r.pendiente_neta_05m, 3),
                   H=round(r.H_talud_m, 2), fe=round(r.f_entrega, 4), ft=round(r.f_entrega_tabla, 4),
                   c=round(r.calzada_kg, 1), ta=round(r.talud_kg, 1), e=round(r.entregado_kg, 2),
                   k=bool(r.en_los_3_pasos)))

cau = gpd.read_file(B / "cumbe_paso1c" / "cauces_5m.gpkg").to_crs(g.crs)
cau = cau.clip((x0, y0, x1, y1))
cauces = "".join(ruta(geom, 8) for geom in cau.geometry if geom is not None and not geom.is_empty)
pts = gpd.read_file(B / "cumbe_paso3b" / "puntos_descarga.gpkg").to_crs(g.crs)
puntos = [[round((p.x - x0) * esc, 1), round((y1 - p.y) * esc, 1), int(e > 0)]
          for p, e in zip(pts.geometry, pts.entrega)]

# ------------------------------------------------------------------ números del simulador
ent_tot = g.entregado_kg.sum()
n_ent = int((g.entregado_kg > 0).sum())
km_ent = g.largo_m[g.entregado_kg > 0].sum() / 1000
crit = g.en_los_3_pasos.astype(bool)
top20 = g.entregado_kg.nlargest(20).sum() / ent_tot
NUM = dict(n_tramos=len(g), km=round(g.largo_m.sum() / 1000, 1), producido_t=round(g.producido_kg.sum() / 1000),
           entregado_t=round(ent_tot / 1000, 1), n_entregan=n_ent, km_entregan=round(km_ent, 1),
           n_criticos=int(crit.sum()), km_criticos=round(g.largo_m[crit].sum() / 1000, 1),
           pct_criticos=round(100 * g.entregado_kg[crit].sum() / ent_tot), pct_top20=round(100 * top20),
           P_MM=round(P_MM, 1), fl=round(fl_central, 3), n_puntos=len(pts), n_puntos_entregan=int((pts.entrega > 0).sum()))

# ------------------------------------------------------------------ comprobación del rango (C10)
m = pd.read_csv(B / "cumbe_paso3" / "filtro_c10" / "muestras_c10.csv")
muestras = [[round(a, 3), round(b, 1), int(c)] for a, b, c in zip(m.tasa_mediana_lastre, m.total_entregado_t, m.acepta_c10)]
pc = lambda x: [round(float(v), 1) for v in np.percentile(x, [5, 50, 95])]
NUM.update(c10_n=int(m.acepta_c10.sum()), c10_todas=pc(m.total_entregado_t),
           c10_acept=pc(m.total_entregado_t[m.acepta_c10]),
           c10_min=round(float(m.total_entregado_t[m.acepta_c10].min()), 1),
           c10_max=round(float(m.total_entregado_t[m.acepta_c10].max()), 1))
sens = pd.read_csv(B / "cumbe_paso3" / "sensibilidad.csv")
sens_tot = sens[sens.salida.str.startswith("total")].nlargest(6, "aporte_varianza")
sens_ord = sens[sens.salida.str.startswith("orden")].nlargest(4, "aporte_varianza")
NOMBRE_PAR = dict(traf_liviano="Tráfico en vías de uso liviano", geo="Tasa base del suelo (geología)",
                  edad="Tiempo desde el último perfilado", drenaje_actual="Cuántos desfogues tiene hoy la vía",
                  lluvia_mm="Lluvia anual", n="Cuánto pesa la pendiente", traf_moderado="Tráfico en vías de uso moderado",
                  traf_ocasional="Tráfico ocasional", cobertura="Cobertura del talud", escala_talud="Altura del talud",
                  tierra="Calidad de los caminos de tierra", grava="Calidad del lastre", ancho_escala="Ancho de la vía",
                  tope_pend="Tope del efecto de la pendiente", carcavas="Entrega por cárcavas")
sens_js = dict(total=[[NOMBRE_PAR.get(r.factor, r.factor), round(r.aporte_varianza, 3)] for r in sens_tot.itertuples()],
               orden=[[NOMBRE_PAR.get(r.factor, r.factor), round(r.aporte_varianza, 3)] for r in sens_ord.itertuples()])
TASAS = [  # verificadas en las tablas originales (referencias/texto_completo/pdf_revisiones/notas_revisiones.md)
    ["Brown, Virginia, gravel 2", 1.6, 1250, "sin tráfico"], ["Brown, Virginia, gravel 1", 1.3, 1250, "sin tráfico"],
    ["Brown, Virginia, gravel 4", 1.2, 1250, "sin tráfico"], ["Brown, Virginia, gravel 3", 1.0, 1250, "sin tráfico"],
    ["Sheridan, Australia, R9", 1.40, 855, "3 369 camiones/año"], ["Sheridan, Australia, R1", 1.14, 1517, "1 685 camiones/año"],
    ["Sheridan, Australia, R4", 0.63, 1173, "1 020 camiones/año"], ["Sheridan, Australia, R3", 0.43, 1385, "sin tráfico"],
    ["Sheridan, Australia, R2", 0.38, 1270, "389 camiones/año"], ["Sheridan, Australia, R5", 0.38, 1413, "727 camiones/año"],
    ["Sheridan, Australia, R6", 0.33, 1523, "129 camiones/año"]]
NUM["tasa_central"] = round(float(np.median((g.calzada_kg / (g.largo_m * g.W_m))[g.superficie_modelo == "LASTRE"])), 2)

# ------------------------------------------------------------------ optimizador
fr = pd.read_csv(B / "cumbe_paso4" / "frente.csv")
c_todo = fr.costo.max()
idx = np.unique(np.r_[np.linspace(0, len(fr) - 1, 400).astype(int)])
frente = [[round(a, 2), round(b, 4)] for a, b in zip(fr.costo.iloc[idx], fr.reduccion.iloc[idx])]
comp = pd.read_csv(B / "cumbe_paso4" / "comparacion.csv")
reglas = [[round(r.costo, 1), round(r.reduccion_regla, 4), int(r.n_tramos)] for r in comp.itertuples()
          if r.regla.startswith("los")]
rc = comp[comp.regla.str.startswith("drenaje")].iloc[0]
NUM.update(c_todo=round(c_todo), crit_costo=round(rc.costo), crit_red=round(100 * rc.reduccion_regla),
           crit_opt=round(100 * rc.reduccion_optima), crit_veces=round(rc.veces_mas_reduccion, 1),
           crit_n=int(rc.n_tramos))
sol = pd.read_csv(B / "cumbe_paso4" / "soluciones_por_presupuesto.csv")
pres = []
for col in [c for c in sol.columns if c.startswith("p")]:
    k = int(col[1:])
    ok = fr.costo <= k / 100 * c_todo + 1e-9
    j = fr.sedimento_kg.where(ok).idxmin()
    pres.append(dict(p=k, costo=round(fr.costo[j], 1), red=round(fr.reduccion[j], 4),
                     x="".join(str(v) for v in sol[col])))
sol_ids = sol.id_tramo.tolist()
rob = pd.read_csv(B / "cumbe_paso4" / "robustez.csv")
robus = []
for nom, d in [("Las 200 combinaciones", rob), (f"Solo las {NUM['c10_n']} aceptadas por las mediciones", rob[rob.acepta_c10])]:
    for p in [0.1, 0.25, 0.5]:
        r = d[d.presupuesto == p]
        robus.append([nom, int(p * 100), *[round(100 * v) for v in r.reduccion_solucion_central.quantile([.05, .5, .95])],
                      round(100 * (r.reduccion_solucion_central > r.reduccion_regla).mean())])
    r = d[d.presupuesto == 0.1]
    robus.append([nom, "crit", round(float((r.criticos_reduccion_optimo / r.criticos_reduccion_regla).median()), 1),
                  round(100 * (r.criticos_reduccion_optimo > r.criticos_reduccion_regla).mean())])
resumen4 = (B / "cumbe_paso4" / "resumen.txt").read_text(encoding="utf-8")
m_ = re.search(r"baja en promedio (\d+)% .*?mediana (\d+)%", resumen4)
NUM.update(D_media=int(m_.group(1)), D_mediana=int(m_.group(2)))
m_ = re.search(r"mediana ([\d.]+)%, máximo ([\d.]+)%", resumen4)
NUM.update(nsga_med=m_.group(1), nsga_max=m_.group(2))
NUM["n_frente"] = len(fr)
r_ = [re.search(rf"  {k}% del costo total \(\d+ u.\): reduce (\d+)%", resumen4).group(1) for k in (10, 25, 50)]
veces = [float(v) for v in re.findall(r"× ([\d.]+) frente a los críticos", resumen4)]
r3 = (B / "cumbe_paso3" / "resumen.txt").read_text(encoding="utf-8")
sp = re.search(r"Spearman ([\d.]+) / ([\d.]+) / ([\d.]+)", r3).groups()
NUM.update(r10=r_[0], r25=r_[1], r50=r_[2], cost_min=f"{min(veces):.1f}", cost_max=f"{max(veces):.1f}",
           sp=" / ".join(sp), sp5=sp[0], gana_min=min(round(100 * (rob[rob.presupuesto == p].reduccion_solucion_central
                                                                    > rob[rob.presupuesto == p].reduccion_regla).mean()) for p in [0.1, 0.25, 0.5]))

# ------------------------------------------------------------------ literatura y registro
prisma = (B / "referencias" / "busqueda_20261211" / "prisma.txt").read_text(encoding="utf-8")
num = lambda pat: int(re.search(pat, prisma).group(1))
PRISMA = [["Descargados (4 búsquedas)", num(r"Total descargado: (\d+)")], ["Sin duplicados", num(r"Registros únicos: (\d+)")],
          ["Revisados por título y resumen", num(r"Revisados por título y resumen: (\d+)")],
          ["Pasan a texto completo", num(r"Pasan a lectura del texto completo \(incluidos \+ quizá\): (\d+)")],
          ["Leídos completos (tanda 1)", 48], ["Con tasas medidas de lastre usadas", 2]]

reg = []
for lin in (B / "registro_decisiones_cumbe.md").read_text(encoding="utf-8").splitlines():
    if lin.startswith("| ") and not lin.startswith("| Código") and not lin.startswith("|---"):
        cel = [c.strip() for c in lin.strip().strip("|").split("|")]
        if len(cel) >= 5:
            reg.append(cel[:5])


def md(s):
    # sin citas ni menciones de quién aprobó: el registro se lee como documento técnico
    s = re.sub(r"\s*Pedro[^«.]*«[^»]*»\.?", "", s)
    s = re.sub(r"\s*\(?[^.(]*\bPedro\b[^.)]*\)?\.?", "", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def md_viejo(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def estado(cod, apro):
    if cod.startswith("H"):
        return "descartada"
    return "provisional" if re.search(r"provisional|pendiente", apro, re.I) else "vigente"


# el registro se muestra sin la columna de aprobación: solo el estado de cada decisión
reg_html = "".join(f"<tr><td class='cod'>{a}</td><td>{b}</td><td>{md(c)}</td><td class='peq'>{md(d)}</td>"
                   f"<td class='peq'>{estado(a, e)}</td></tr>" for a, b, c, d, e in reg)


# ------------------------------------------------------------------ imágenes
def img(ruta_rel, ancho=1300):
    im = Image.open(B / ruta_rel).convert("RGB")
    if im.width > ancho:
        im = im.resize((ancho, round(im.height * ancho / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


IMG = dict(orto=img("datos/vista_ortofoto.png"), ubic=img("cumbe_paso1/informe/figuras/f1_ubicacion.png", 700),
           relieve=img("cumbe_paso1/informe/figuras/f2_relieve.png", 800),
           clasif=img("cumbe_paso1b/revision_clasificacion.png"), v3=img("cumbe_paso1c/mapa_v3.png", 1000),
           perfiles=img("cumbe_paso3b/perfiles_ejemplo.png"), descarga=img("cumbe_paso3b/mapa_descarga.png", 1000))

DATA = dict(W=W_SVG, H=H_SVG, tramos=tr, cauces=cauces, puntos=puntos, num=NUM, muestras=muestras, sens=sens_js,
            tasas=TASAS, frente=frente, reglas=reglas, pres=pres, sol_ids=sol_ids, robus=robus, prisma=PRISMA, B0=B0)

html = (B / "informe_cumbe" / "plantilla.html").read_text(encoding="utf-8")
for k, v in IMG.items():
    html = html.replace("{{IMG_" + k + "}}", v)
for k, v in NUM.items():
    html = html.replace("{{" + k + "}}", str(v) if not isinstance(v, list) else " / ".join(str(a) for a in v))
html = html.replace("{{REGISTRO}}", reg_html).replace("{{FECHA}}", pd.Timestamp.today().strftime("%d-%m-%Y"))
html = html.replace("/*DATA*/", "const D = " + json.dumps(DATA, ensure_ascii=False) + ";")
faltan = set(re.findall(r"\{\{(\w+)\}\}", html))
if faltan:
    raise SystemExit(f"Marcadores sin valor: {faltan}")
OUT.write_text(html, encoding="utf-8")
print(f"{OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")
print(json.dumps(NUM, ensure_ascii=False))

# ================================================================== versión PDF
val = (B / "cumbe_validacion" / "resumen.txt").read_text(encoding="utf-8")
busca = lambda pat, k=1: re.search(pat, val).group(k)
fila_conf = lambda nombre: re.search(nombre + r"\s+([\d.]+)\s+([\d.]+)", val)
fp_, fs_ = fila_conf(r"\n\s+pavimentada"), fila_conf(r"sin pavimentar")
V = dict(v_n=busca(r"tramos comparados: (\d+)"), v_km=busca(r"tramos comparados: \d+ de \d+ \(([\d.]+) km"),
         v_coinc=busca(r"coincidencia por km: (\d+%)"), v_kappa=busca(r"kappa de Cohen: ([\d.-]+)"),
         v_osm=busca(r"origen de la estimación, OSM: \d+ tramos, coincide (\d+%)"),
         v_orto=busca(r"origen de la estimación, ortofoto: \d+ tramos, coincide (\d+%)"),
         v_pp=fp_.group(1), v_ps=fp_.group(2), v_sp=fs_.group(1), v_ss=fs_.group(2),
         a2_n=busca(r"(\d+) tramos \(([\d.]+) km\); de ellos"), a2_km=busca(r"(\d+) tramos \(([\d.]+) km\); de ellos", 2),
         a2_nc=busca(r"lastre o tierra: (\d+) tramos"), a2_kmc=busca(r"lastre o tierra: \d+ tramos \(([\d.]+) km"),
         a2_nombres=busca(r"por nombre: (.+)").replace("sin nombre", "otros sin nombre"),

         v_b_n=busca(r"tramos: (\d+) \(lastre según OSM"), v_b_acierto=busca(r"acierto: (\d+%)"),
         v_b_kappa=busca(r"acierto: \d+%; kappa ([\d.]+)"), v_b_lastre=busca(r"lastre bien reconocido (\d+%)"),
         v_b_pav=busca(r"pavimento bien reconocido (\d+%)"),
         v_c_n=busca(r"superficie del inventario: (\d+) de"), v_c_km=busca(r"superficie del inventario: \d+ de \d+ \(([\d.]+) km"),
         v_c_ent=busca(r"de los 425 que entregan: con superficie del inventario (\d+)"),
         v_c_crit=busca(r"de los 93 críticos: sobre el inventario (\d+)"),
         v_d_lc=busca(r"calculada ([\d.]+); 1:50 000"), v_d_lr=busca(r"1:50 000 ([\d.]+)\n"),
         v_d50a=busca(r"a ≤ 50 m: (\d+%)"), v_d50b=busca(r"a ≤ 50 m: \d+% .*?; (\d+%)"),
         v_e_anios=busca(r"casi completos \(≥ 350 días\): (\d+)"), v_e_media=busca(r"media (\d+) mm"),
         v_e_q=busca(r"cuartiles (\d+–\d+)"))
antes = (B / "cumbe_paso3" / "v1_antes_D4" / "resumen.txt").read_text(encoding="utf-8")
ma = pd.read_csv(B / "cumbe_paso3" / "v1_antes_D4" / "filtro_c10" / "muestras_c10.csv")
V.update(antes_t=re.search(r"Entregado a las quebradas: ([\d.]+) t/año", antes).group(1),
         antes_rango=" / ".join(str(v) for v in pc(ma.total_entregado_t[ma.acepta_c10])))
ej = g.loc[g.entregado_kg.idxmax()]
fs_e = {"PAVIMENTO": .03, "TIERRA": 1.0}.get(ej.superficie_modelo, .2)
ft_e = {"ocasional": 1.0, "moderado": 10.0}.get(ej.trafico, 2.0)
fp_e = min((max(ej.pendiente_neta_05m, .5) / 7.5) ** 2, 2.5)
calz = B0 * fs_e * ft_e * ej.largo_m * ej.W_m * fp_e * fl_central
tal = B0 * .2014 * ej.largo_m * ej.H_talud_m * fl_central
pasos = [("B₀ (kg/m²/año)", f"{B0:.3f}"), ("× superficie", f"{fs_e}"), ("× tráfico", f"{ft_e}"),
         ("× área de calzada (m²)", f"{ej.largo_m * ej.W_m:.0f}"), ("× pendiente", f"{fp_e:.2f}"), ("× lluvia", f"{fl_central:.3f}"),
         ("= calzada (kg/año)", f"{calz:,.0f}"), ("+ talud (kg/año)", f"{tal:,.0f}"), ("× fracción de entrega", f"{ej.f_entrega:.2f}"),
         ("= entregado, cálculo independiente (kg/año)", f"{(calz + tal) * ej.f_entrega:,.0f}"),
         ("= entregado, simulador (kg/año)", f"{ej.entregado_kg:,.0f}")]
assert abs((calz + tal) * ej.f_entrega - ej.entregado_kg) < 1, "el ejemplo no coincide con el simulador"
NOMS = {"LASTRE": "lastre", "TIERRA": "tierra", "PAVIMENTO": "pavimento"}
filas = lambda L: "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in L)
rob_f = [[r[0], f"{r[1]} %", f"{r[2]} / {r[3]} / {r[4]} %", f"{r[5]} %"] for r in robus if r[1] != "crit"]
rob_f += [[r[0], "regla de los críticos", f"× {r[2]} (mediana)", f"{r[3]} %"] for r in robus if r[1] == "crit"]
REP = dict(PRISMA_FILAS=filas([[a, f"{b:,}".replace(",", " ")] for a, b in PRISMA]), EJ_FILAS=filas(pasos),
           SENS_TOT=filas([[a, f"{100 * b:.0f} %"] for a, b in sens_js["total"]]),
           SENS_ORD=filas([[a, f"{100 * b:.0f} %"] for a, b in sens_js["orden"]]),
           TASAS_FILAS=filas([[a, f"{b:.2f}", c, d] for a, b, c, d in TASAS]), ROBUS_FILAS=filas(rob_f),
           REGISTRO_PDF=reg_html, FECHA=pd.Timestamp.today().strftime("%d-%m-%Y"),
           c10_acept_rango=f"{NUM['c10_acept'][0]:.0f}–{NUM['c10_acept'][2]:.0f}",
           ej_id=int(ej.id_tramo), ej_sup=NOMS.get(ej.superficie_modelo), ej_traf=ej.trafico, ej_S=f"{ej.pendiente_neta_05m:.1f}")
IMGP = dict(anim_sin=img("informe_cumbe/figuras/anim_sin_desfogues.png", 1400), anim_con=img("informe_cumbe/figuras/anim_con_desfogues.png", 1400),
            ubic=IMG["ubic"], v3=IMG["v3"], clasif=IMG["clasif"], perfiles=IMG["perfiles"],
            mapa_sed=img("cumbe_paso3/mapa_sedimento.png", 1400), disp=img("cumbe_paso3/filtro_c10/tasa_vs_total_c10.png", 1400),
            frente=img("cumbe_paso4/frente.png", 1200), medidas=img("cumbe_paso4/mapa_medidas.png", 1200))
h = (B / "informe_cumbe" / "plantilla_pdf.html").read_text(encoding="utf-8")
for k, v in IMGP.items():
    h = h.replace("{{IMG_" + k + "}}", v)
for d in (REP, V):
    for k, v in d.items():
        h = h.replace("{{" + k + "}}", str(v))
for k, v in NUM.items():
    h = h.replace("{{" + k + "}}", str(v) if not isinstance(v, list) else " / ".join(str(a) for a in v))
faltan = set(re.findall(r"\{\{(\w+)\}\}", h))
if faltan:
    raise SystemExit(f"PDF: marcadores sin valor: {faltan}")
HP = B / "informe_cumbe" / "informe_cumbe_pdf.html"
HP.write_text(h, encoding="utf-8")
import subprocess
PDF = B / "informe_cumbe" / "informe_tecnico_cumbe.pdf"
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF}", HP.as_uri()],
               check=True, timeout=180)
print(PDF)
