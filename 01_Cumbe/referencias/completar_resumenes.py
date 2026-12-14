"""Completa los resúmenes que faltan en la búsqueda (Semantic Scholar no trae resumen para ~55 % de los registros).

Para cada registro sin resumen y con DOI, pide el registro del DOI a Crossref (api.crossref.org) y toma el campo
«abstract» si existe. Solo se envía el DOI. Agrega la columna «Fuente del resumen» (Semantic Scholar / Crossref).
Uso: py completar_resumenes.py [carpeta=busqueda_20261211]
Salida: actualiza <carpeta>/matriz_nueva.csv (copia previa en matriz_nueva_antes_crossref.csv)
"""
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
CARPETA = AQUI / next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("carpeta=")), "busqueda_20261211")
F = CARPETA / "matriz_nueva.csv"
if not (CARPETA / "matriz_nueva_antes_crossref.csv").exists():
    shutil.copy(F, CARPETA / "matriz_nueva_antes_crossref.csv")
m = pd.read_csv(F, encoding="utf-8-sig")
if "Fuente del resumen" not in m:
    m["Fuente del resumen"] = m.Abstract.notna().map({True: "Semantic Scholar", False: ""})


def crossref(doi):
    u = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    for intento in range(5):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "research-client"})
            return json.load(urllib.request.urlopen(req, timeout=30))["message"].get("abstract")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (intento + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (intento + 1))
    return None


faltan = m[m.Abstract.isna() & m.DOI.notna()].index
n = 0
for k, i in enumerate(faltan, 1):
    a = crossref(m.at[i, "DOI"])
    if a:
        a = re.sub(r"<[^>]+>", " ", a)            # quita las marcas JATS (<jats:p> …)
        m.at[i, "Abstract"] = re.sub(r"\s+", " ", a).strip()
        m.at[i, "Fuente del resumen"] = "Crossref"
        n += 1
    if k % 100 == 0:
        print(f"{k} de {len(faltan)} consultados; {n} resúmenes encontrados", flush=True)
        m.to_csv(F, index=False, encoding="utf-8-sig")
    time.sleep(0.15)
m.to_csv(F, index=False, encoding="utf-8-sig")
print(f"Listo: {n} resúmenes nuevos de Crossref de {len(faltan)} consultados; sin resumen quedan {m.Abstract.isna().sum()}")
