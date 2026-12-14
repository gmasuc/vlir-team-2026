"""Búsqueda bibliográfica reproducible en Semantic Scholar (API pública, búsqueda «bulk» con operadores lógicos).

Tres búsquedas, una por parte del método (ver revision_matriz_sedimento.md):
  A. sedimento de vías: mediciones y modelos;
  B. optimización de intervenciones contra el sedimento (vías y prácticas de conservación en cuencas);
  C. modelos sustitutos y aprendizaje automático en erosión y sedimento (junto a optimización o manejo);
  D. optimización espacial de uso del suelo o reforestación para reducir sedimento.
Busca en título y resumen, sin límite de año ni de área. Solo se envían las palabras de búsqueda.

Salida (en esta carpeta):
  busqueda_<fecha>/registros.csv       todos los registros, con la columna «busqueda» (A, B, C; varias si se repite)
  busqueda_<fecha>/matriz_nueva.csv    mismas columnas que «Matriz de Hallazgos - Sedimento.csv» + busqueda, resumen y
                                       preselección automática por palabras clave (no reemplaza la revisión humana)
  busqueda_<fecha>/control.csv         si cada referencia de la lista de control aparece
  busqueda_<fecha>/resumen.txt         conteos por búsqueda, duplicados, años y lista de control
Uso: py busqueda_literatura.py [max=3000] [solo_clasificar]
"""
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

AQUI = Path(__file__).resolve().parent
OUT = AQUI / f"busqueda_{date.today():%Y%m%d}"
OUT.mkdir(exist_ok=True)
MAX = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("max")), 3000))
URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
CAMPOS = "title,year,authors,venue,externalIds,abstract,citationCount,publicationTypes,fieldsOfStudy,openAccessPdf,url"

# Sintaxis de Semantic Scholar: + = Y, | = O, - = NO, "frase", * = prefijo, paréntesis
BUSQUEDAS = {
    "A": '("unpaved road*" | "unsealed road*" | "gravel road*" | "forest road*" | "dirt road*" | "rural road*" | '
         '"logging road*" | "low-volume road*" | "skid trail*") + (erosion | "sediment production" | "sediment yield" | '
         '"sediment delivery" | "soil loss" | runoff | connectivity | gully)',
    "B": '(road* | "best management practice*" | "conservation practice*") + (sediment* | erosion) + '
         '(optimization | optimisation | "multi-objective" | multiobjective | NSGA* | "genetic algorithm*" | '
         '"integer programming" | "dynamic programming" | "simulated annealing" | metaheuristic* | '
         '"evolutionary algorithm*") + (watershed* | catchment* | stream* | "forest road*")',
    # C afinada (11-12-2026): el aprendizaje automático tiene que ir junto a optimización, prácticas de manejo o apoyo
    # a la decisión; antes «scenario*» traía muchos mapas de susceptibilidad sin relación con el método
    "C": '(surrogate | metamodel* | emulator | "machine learning" | "neural network*" | "graph neural network*" | '
         '"random forest" | "gradient boosting") + (erosion | "sediment yield" | "sediment transport" | '
         '"sediment delivery" | SWAT | WEPP | RUSLE) + (optimization | optimisation | "multi-objective" | NSGA* | '
         '"genetic algorithm*" | "management practice*" | "decision support")',
    # D (11-12-2026): optimización espacial de uso del suelo o reforestación para reducir sedimento (antecedente CAMF)
    "D": '(reforestation | afforestation | "land use" | "land-use" | "land allocation" | "spatial allocation" | '
         '"spatial targeting" | "conservation investment*") + (sediment* | erosion | "soil loss") + '
         '(optimization | optimisation | "integer programming" | heuristic* | "genetic algorithm*" | "multi-objective" | '
         'metaheuristic* | "spatial optimization")',
}

# Lista de control: referencias verificadas del documento de respaldo (respaldo_metodo_cumbe.md)
CONTROL = {
    "Luce y Black 1999": "sediment production from forest roads in western oregon",
    "Reid y Dunne 1984": "sediment production from forest road surfaces",
    "Fu et al. 2010": "review of surface erosion and sediment delivery models for unsealed roads",
    "Madej et al. 2006": "optimization strategies for sediment reduction practices on roads",
    "Thompson et al. 2010": "forest road erosion control using multiobjective optimization",
    "Efta y Chung 2014": "planning best management practices to reduce sediment delivery from forest roads",
    "Elliot et al. 2023": "measuring and modeling impacts of gravel road design on sediment generation",
    "Ramos-Scharron y MacDonald 2005": "measurement and prediction of sediment production from unpaved roads",
    "Ramos-Scharron y MacDonald 2007": "development and application of a gis-based sediment budget model",
    "Croke y Mockler 2001": "gully initiation and road-to-stream linkage",
    "Wemple et al. 1996": "channel network extension by logging roads",
    "Sidle et al. 2004": "erosion processes in steep terrain",
    "Ziegler et al. 2000": "runoff generation and sediment production on unpaved roads",
    "Sheridan y Noske 2007": "catchment-scale contribution of forest roads to stream exports",
    "Foltz y Truebe 2003": "locally available aggregate and sediment production",
    "Wang et al. 2022": "adapting the wepp hillslope model and tls technology",
    "Veith et al. 2003": "optimization procedure for cost effective bmp placement",
    "Veith et al. 2004": "cost-effective bmp placement: optimization versus targeting",
    "Arabi et al. 2006": "cost-effective allocation of watershed management practices using a genetic algorithm",
    "Maringanti et al. 2009": "multiobjective optimization tool for the selection and placement of best management",
    "Kalcic et al. 2015": "spatial optimization of six conservation practices using swat",
    "Rabotyagov et al. 2014": "cost-effective targeting of conservation investments",
    "Ezzati et al. 2020": "multi-criteria decision analysis and optimization modeling approach to spatially operational road",
    "Razavi et al. 2012": "review of surrogate modeling in water resources",
    "Zhang et al. 2009": "approximating swat model using artificial neural network",
    "Vanegas et al. 2012": "allocating reforestation areas for sediment flow minimization",
    "Castillo-Reyes et al. 2024": "spatially targeted afforestation to minimize sediment loss",
}


def pedir(params, intentos=40):
    """Consulta con reintentos: la API anónima comparte un cupo y responde 429 cuando está ocupada."""
    u = URL + "?" + urllib.parse.urlencode(params)
    espera = 5
    for _ in range(intentos):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "research-client"})
            return json.load(urllib.request.urlopen(req, timeout=90))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(espera); espera = min(espera * 1.5, 60); continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(espera); espera = min(espera * 1.5, 60)
    raise RuntimeError("la API no respondió tras varios intentos")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split()


registros, total = {}, {}
SOLO_CLASIFICAR = "solo_clasificar" in sys.argv
if SOLO_CLASIFICAR:   # rehace la preselección y las salidas con los registros ya descargados hoy
    with open(OUT / "registros.csv", encoding="utf-8-sig") as f:
        for d in csv.DictReader(f):
            registros[(d["doi"] or d["titulo"]).lower()] = {
                "busqueda": d["busqueda"], "title": d["titulo"], "year": int(float(d["anio"])) if d["anio"] else None,
                "authors": [{"name": x} for x in d["autores"].split("; ") if x], "venue": d["revista"],
                "externalIds": {"DOI": d["doi"]} if d["doi"] else {}, "citationCount": int(d["citas"] or 0),
                "publicationTypes": [x for x in d["tipo"].split("; ") if x],
                "fieldsOfStudy": [x for x in d["areas"].split("; ") if x],
                "openAccessPdf": {"url": d["acceso_abierto"]} if d["acceso_abierto"] else None, "url": d["url"],
                "abstract": d["resumen"]}
    total = {k: int(re.search(rf"^{k}: (\d+)", (OUT / "resumen.txt").read_text(encoding="utf-8"), re.M).group(1))
             for k in BUSQUEDAS}
for k, q in ({} if SOLO_CLASIFICAR else BUSQUEDAS).items():
    params, n = {"query": q, "fields": CAMPOS}, 0
    while True:
        r = pedir(params)
        total[k] = r.get("total", 0)
        for p in r.get("data", []):
            if not p.get("title"):
                continue
            clave = (p.get("externalIds") or {}).get("DOI") or " ".join(norm(p["title"]))
            clave = clave.lower()
            if clave in registros:
                registros[clave]["busqueda"] += k
            else:
                p["busqueda"] = k
                registros[clave] = p
            n += 1
        print(f"{k}: {n} de {total[k]}", flush=True)
        if not r.get("token") or n >= MAX:
            break
        params["token"] = r["token"]
        time.sleep(1.2)

# ---- preselección automática por palabras clave (solo orientativa)
VIA = re.compile(r"\b(unpaved|unsealed|gravel|forest|dirt|rural|logging|low.volume)\s+roads?\b|\bskid trails?\b|\broad(side)?s?\b.*\b(sediment|erosion)")
ERO = re.compile(r"erosion|sediment|soil loss|runoff|gully")
OPT = re.compile(r"optimi[sz]|multi.?objective|nsga|genetic algorithm|integer programming|dynamic programming|simulated annealing|metaheuristic|evolutionary")
ML = re.compile(r"machine learning|neural network|random forest|gradient boosting|surrogate|metamodel|emulator|deep learning|graph neural")
RUIDO = re.compile(r"concrete|asphalt mixture|cement|geopolymer|pavement material|dam sediment.*construction|traffic flow prediction")


def presel(p):
    txt = f"{p.get('title') or ''} {p.get('abstract') or ''}".lower()
    marcas = [n for n, rx in [("via", VIA), ("erosion", ERO), ("optimizacion", OPT), ("ml_sustituto", ML)] if rx.search(txt)]
    if RUIDO.search(txt) and "erosion" not in marcas:
        return marcas, "probable excluir (materiales u otro tema)"
    if "erosion" not in marcas:
        return marcas, "probable excluir (no trata erosión ni sedimento)"
    # prioridad según lo que pide cada búsqueda: A = vía + erosión; B y D = erosión + optimización; C = erosión + sustituto
    b = p["busqueda"]
    if ("A" in b and "via" in marcas) or ("B" in b and "optimizacion" in marcas) or ("C" in b and "ml_sustituto" in marcas) \
            or ("D" in b and "optimizacion" in marcas):
        return marcas, "1 revisar primero"
    if "via" in marcas or "optimizacion" in marcas or "ml_sustituto" in marcas:
        return marcas, "2 revisar"
    return marcas, "3 quizá (erosión sin vía, optimización ni sustituto)"


# ---- salidas
filas = list(registros.values())
with open(OUT / "registros.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["busqueda", "titulo", "anio", "autores", "revista", "doi", "citas", "tipo", "areas", "acceso_abierto", "url", "resumen"])
    for p in filas:
        w.writerow([p["busqueda"], p["title"], p.get("year"), "; ".join(a.get("name", "") for a in p.get("authors") or []),
                    p.get("venue"), (p.get("externalIds") or {}).get("DOI"), p.get("citationCount"),
                    "; ".join(p.get("publicationTypes") or []), "; ".join(p.get("fieldsOfStudy") or []),
                    (p.get("openAccessPdf") or {}).get("url"), p.get("url"), p.get("abstract")])

with open(AQUI / "Matriz de Hallazgos - Sedimento.csv", encoding="utf-8-sig") as f:
    cols = next(csv.reader(f))
with open(OUT / "matriz_nueva.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Busqueda (A/B/C)", "Preseleccion automatica", "Marcas"] + cols + ["Abstract"])
    for p in sorted(filas, key=lambda p: (p["busqueda"], -(p.get("citationCount") or 0))):
        marcas, pre = presel(p)
        fila = {c: "" for c in cols}
        fila.update({"Authors": "; ".join(a.get("name", "") for a in p.get("authors") or []), "Title": p["title"],
                     "Year": p.get("year") or "", "Source title": p.get("venue") or "",
                     "Cited by": p.get("citationCount") or "", "DOI": (p.get("externalIds") or {}).get("DOI") or "",
                     "Link": p.get("url") or "", "Document Type": "; ".join(p.get("publicationTypes") or []),
                     "Source": "Semantic Scholar", "Search String": BUSQUEDAS[p["busqueda"][0]],
                     "Open Access": "sí" if p.get("openAccessPdf") else ""})
        w.writerow([p["busqueda"], pre, ", ".join(marcas)] + [fila[c] for c in cols] + [p.get("abstract") or ""])

titulos = {" ".join(norm(p["title"])): p for p in filas}
ctrl = []
for nombre, frag in CONTROL.items():
    f_ = " ".join(norm(frag))
    hit = next((p for t, p in titulos.items() if f_ in t), None)
    ctrl.append((nombre, "sí" if hit else "no", hit["busqueda"] if hit else ""))
with open(OUT / "control.csv", "w", newline="", encoding="utf-8-sig") as f:
    csv.writer(f).writerows([("referencia", "encontrada", "busqueda")] + ctrl)

from collections import Counter
pres = Counter(presel(p)[1] for p in filas)
anios = [p.get("year") for p in filas if p.get("year")]
with open(OUT / "resumen.txt", "w", encoding="utf-8") as f:
    f.write(f"Búsqueda en Semantic Scholar, {date.today():%d-%m-%Y}\n\n")
    for k in BUSQUEDAS:
        f.write(f"{k}: {total[k]} resultados en la base; descargados {sum(1 for p in filas if k in p['busqueda'])}\n")
    f.write(f"Registros únicos: {len(filas)} (en más de una búsqueda: {sum(1 for p in filas if len(p['busqueda']) > 1)})\n")
    f.write(f"Años: {min(anios)}–{max(anios)}\n\nPreselección automática:\n")
    for k_, v in pres.most_common():
        f.write(f"  {k_}: {v}\n")
    enc = sum(1 for c in ctrl if c[1] == "sí")
    f.write(f"\nLista de control: {enc} de {len(ctrl)} encontradas\n")
    for c in ctrl:
        f.write(f"  {c[1]:>2}  {c[0]} {c[2]}\n")
print((OUT / "resumen.txt").read_text(encoding="utf-8"))
