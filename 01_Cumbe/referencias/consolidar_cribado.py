"""Junta las decisiones de la revisión por título y resumen (cribado) y arma las salidas para el grupo.

Entradas (en <carpeta>/cribado/): lote_NN.csv y decisiones_NN.csv (una fila por registro: id, decision, codigo, nota)
y grupos*.csv (de qué grupo salió cada registro). Los criterios están en criterios_revision.md (v1.1).
Uso: py consolidar_cribado.py [carpeta=busqueda_20261211]
Salidas en <carpeta>/:
  matriz_cribada.csv          matriz_nueva.csv con la decisión, el código y la nota de cada registro
  incluidos_por_busqueda.csv  los incluidos y los «quizá» (pasan a texto completo), con su búsqueda
  prisma.txt                  conteos de cada etapa (PRISMA 2020) y la lista de control
  segundo_revisor.xlsx        muestra al azar del 20 % (estratificada por búsqueda y decisión), sin la decisión
  segundo_revisor_clave.csv   la decisión de Claude para esa muestra (no se entrega al segundo revisor)
"""
import ast
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
CARPETA = AQUI / next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("carpeta=")), "busqueda_20261211")
CRIB = CARPETA / "cribado"

m = pd.read_csv(CARPETA / "matriz_nueva.csv", encoding="utf-8-sig")
dec = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str).assign(lote=f.stem[-2:])
                 for f in sorted(CRIB.glob("decisiones_*.csv"))], ignore_index=True)
grp = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(CRIB.glob("grupos*.csv"))], ignore_index=True)
assert dec.id.is_unique and grp.id.is_unique, "hay registros repetidos entre lotes"
assert set(dec.id) == set(grp.id), "lotes y grupos no coinciden"
dec = dec.merge(grp, on="id")
dec["nota"] = dec.nota.fillna("")

# los que el filtro por palabras excluyó sin revisar: tienen resumen y no hablan de erosión ni sedimento (v1.1)
auto = m[m["Preseleccion automatica"].str.startswith("probable") & ~m.id.isin(dec.id)]
assert auto.Abstract.notna().all(), "un registro sin resumen quedó excluido sin revisar"

DEC_EN = {"incluir": "Include", "excluir": "Exclude", "quizá": "Maybe"}
d = dec.set_index("id")
m["Etapa"] = "revisado por título y resumen"
m.loc[m.id.isin(auto.id), "Etapa"] = "excluido por filtro automático (con resumen, sin palabras de erosión)"
m["Codigo de motivo"] = m.id.map(d.codigo).fillna("X1")
m["Selection decision (Include / Exclude / Maybe)"] = m.id.map(d.decision).map(DEC_EN).fillna("Exclude")
m["Reason for decision (brief text)"] = m.id.map(d.nota).fillna("filtro automático: sin erosión ni sedimento en título y resumen")
m["Reviewer"] = m.id.map(lambda i: "Claude (cribado 1)" if i in d.index else "filtro automático")
m["Lote"] = m.id.map(d.lote)
m.to_csv(CARPETA / "matriz_cribada.csv", index=False, encoding="utf-8-sig")

# ---- incluidos y «quizá», por búsqueda
pasan = m[m["Selection decision (Include / Exclude / Maybe)"].isin(["Include", "Maybe"])]
cols = ["id", "Busqueda (A/B/C)", "Codigo de motivo", "Selection decision (Include / Exclude / Maybe)", "Title", "Year",
        "Source title", "DOI", "Reason for decision (brief text)", "Fuente del resumen"]
pasan[cols].sort_values(["Selection decision (Include / Exclude / Maybe)", "Codigo de motivo", "Year"],
                        ascending=[False, True, False]).to_csv(CARPETA / "incluidos_por_busqueda.csv", index=False, encoding="utf-8-sig")

# ---- lista de control (las 27 referencias clave del método)
texto = (AQUI / "busqueda_literatura.py").read_text(encoding="utf-8")
CONTROL = ast.literal_eval(re.search(r"CONTROL = (\{.*?\n\})", texto, re.S).group(1))


def norm(s):
    s = re.sub(r"[^\w]+", " ", str(s).lower())   # guiones tipográficos y signos → espacio
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", s))


tit = m.assign(t=m.Title.map(norm))
filas_ctrl = []
for nombre, frag in CONTROL.items():
    h = tit[tit.t.str.contains(norm(frag), regex=False)]
    if h.empty:
        filas_ctrl.append(f"  no está en la búsqueda  {nombre}")
    else:
        r = h.iloc[0]
        filas_ctrl.append(f"  {r['Selection decision (Include / Exclude / Maybe)']:<8} {r['Codigo de motivo']:<3} {nombre}  ({r.id}, {r.Etapa.split(' (')[0]})")

# ---- PRISMA 2020
res = (CARPETA / "resumen.txt").read_text(encoding="utf-8")
desc = {b: int(n) for b, n in re.findall(r"^([ABCD]): \d+ resultados en la base; descargados (\d+)", res, re.M)}
rev = m[m.Etapa.str.startswith("revisado")]
cuenta = rev["Selection decision (Include / Exclude / Maybe)"].value_counts()
lin = ["Revisión por título y resumen, caso Cumbe (criterios_revision.md v1.1)", "",
       "IDENTIFICACIÓN (Semantic Scholar, 11-12-2026)"]
lin += [f"  Búsqueda {b}: {n} registros descargados" for b, n in desc.items()]
lin += [f"  Total descargado: {sum(desc.values())}",
        f"  Duplicados quitados (registro en más de una búsqueda): {sum(desc.values()) - len(m)}",
        f"  Registros únicos: {len(m)}",
        f"  Resúmenes: Semantic Scholar {(m['Fuente del resumen'] == 'Semantic Scholar').sum()}, Crossref {(m['Fuente del resumen'] == 'Crossref').sum()}, sin resumen {m.Abstract.isna().sum()}",
        "", "CRIBADO",
        f"  Excluidos por filtro automático (con resumen, sin palabras de erosión): {len(auto)}",
        f"  Revisados por título y resumen: {len(rev)}",
        f"    excluidos: {cuenta.get('Exclude', 0)}",
        f"    quizá (pasan a texto completo): {cuenta.get('Maybe', 0)}",
        f"    incluidos: {cuenta.get('Include', 0)}",
        f"  Pasan a lectura del texto completo (incluidos + quizá): {len(pasan)}",
        "", "Motivos de exclusión (revisados):"]
x = rev[rev["Selection decision (Include / Exclude / Maybe)"] == "Exclude"]["Codigo de motivo"].value_counts()
lin += [f"  {k}: {v}" for k, v in x.items()]
lin += ["", "Incluidos por código:"]
lin += [f"  {k}: {v}" for k, v in rev[rev["Selection decision (Include / Exclude / Maybe)"] == "Include"]["Codigo de motivo"].value_counts().items()]
lin += ["", "Incluidos y quizá según la búsqueda que los encontró (un registro puede estar en varias):"]
for b in "ABCD":
    s = pasan[pasan["Busqueda (A/B/C)"].str.contains(b)]
    lin.append(f"  {b}: incluidos {(s['Selection decision (Include / Exclude / Maybe)'] == 'Include').sum()}, quizá {(s['Selection decision (Include / Exclude / Maybe)'] == 'Maybe').sum()}")
lin += ["", "Revisados con solo título (sin resumen): " + str(rev.Abstract.isna().sum())
        + "; de ellos quizá " + str((rev.Abstract.isna() & (rev['Selection decision (Include / Exclude / Maybe)'] == 'Maybe')).sum()),
        "", "Lista de control (27 referencias clave):"] + filas_ctrl
(CARPETA / "prisma.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
print("\n".join(lin))

# ---- muestra del 20 % para el segundo revisor (estratificada por búsqueda principal y decisión)
rev = rev.assign(estrato=rev["Busqueda (A/B/C)"].str[0] + "_" + rev["Selection decision (Include / Exclude / Maybe)"])
mu = rev.groupby("estrato").sample(frac=0.2, random_state=2026).sample(frac=1, random_state=1)
hoja = mu[["id", "Busqueda (A/B/C)", "Title", "Year", "Source title", "Abstract"]].assign(
    **{"Decisión (incluir / excluir / quizá)": "", "Código (ver criterios)": "", "Nota": ""})
with pd.ExcelWriter(CARPETA / "segundo_revisor.xlsx") as w:
    hoja.to_excel(w, sheet_name="muestra", index=False)
mu[["id", "estrato", "Selection decision (Include / Exclude / Maybe)", "Codigo de motivo"]].to_csv(
    CARPETA / "segundo_revisor_clave.csv", index=False, encoding="utf-8-sig")
print(f"\nMuestra para el segundo revisor: {len(mu)} registros ({len(mu) / len(rev):.0%} de los revisados)")
