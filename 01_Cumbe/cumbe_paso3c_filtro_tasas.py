"""Cumbe, paso 3c: filtro de las muestras del simulador con tasas medidas (decisión C10).

Objetivo: acotar el total de sedimento del simulador v1.1 con tasas medidas en vías de lastre,
sin calibrar ningún parámetro a un valor objetivo.

Regla C10 (aprobada por Pedro el 15-12-2026, fijada ANTES de aplicarla):
  - Se acepta una muestra de la sensibilidad si la mediana, sobre los tramos de LASTRE, de la
    tasa producida en la calzada (kg/m²/año) cae entre 0.15 y 1.6.
  - 0.15–1.6 = unión de los valores medidos (Brown 2014: 1.0–1.6; Sheridan y Noske 2005:
    0.33–1.40) y de los mismos llevados a la lluvia de Cumbe, 673 mm (0.15–1.10).
    Detalle: referencias/texto_completo/pdf_revisiones/notas_revisiones.md
  - Se informa el total con y sin filtro y cuántas muestras pasan; con menos de 50 se declara
    que el filtro deja pocas muestras para concluir.
Limitación declarada: solo 2 estudios, de clima templado, ninguno andino.

Entrada: cumbe_paso3/muestras_sensibilidad.npz y cumbe_paso3/tramos_sedimento.csv (simulador v1.1).
Salida: cumbe_paso3/filtro_c10/ (resumen.txt, muestras_c10.csv, parametros_c10.png).
Uso: py cumbe_paso3c_filtro_tasas.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
P3 = BASE / "cumbe_paso3"
OUT = P3 / "filtro_c10"
OUT.mkdir(exist_ok=True)
LIM = (0.15, 1.6)      # C10
N_MIN = 50             # C10

mu = np.load(P3 / "muestras_sensibilidad.npz")
t = pd.read_csv(P3 / "tramos_sedimento.csv").set_index("id_tramo").loc[mu["id_tramo"]]
par = pd.DataFrame(mu["parametros"])
lastre = (t.superficie_modelo == "LASTRE").to_numpy()
area = (t.largo_m * t.W_m).to_numpy()                       # m², ancho central

# tasa por muestra y tramo; el ancho de cada muestra (ancho_escala) también escala el área
area_m = area[None, :] * par["ancho_escala"].to_numpy()[:, None]
tasa = mu["calzada_producida"][:, lastre] / area_m[:, lastre]
med = np.median(tasa, axis=1)
ent = (mu["calzada_entregada"] + mu["talud_entregado"]).sum(1) / 1000   # t/año
ok = (med >= LIM[0]) & (med <= LIM[1])

# valor central del simulador v1.1 (mismas definiciones)
tasa_c = (t.calzada_kg / (t.largo_m * t.W_m))[lastre]
med_c = float(np.median(tasa_c))
tot_c = float(t.entregado_kg.sum() / 1000)

def pct(x):
    return "p5 {:.1f} / p50 {:.1f} / p95 {:.1f}".format(*np.percentile(x, [5, 50, 95]))

lin = [
    "Filtro C10 sobre las muestras del simulador v1.1",
    f"Tramos de lastre: {lastre.sum()} de {len(t)}; muestras: {len(med)}",
    f"Regla: mediana de la tasa en la calzada de lastre entre {LIM[0]} y {LIM[1]} kg/m²/año",
    "",
    f"Tasa mediana por muestra (kg/m²/año): p5 {np.percentile(med,5):.2f} / p50 {np.percentile(med,50):.2f} / p95 {np.percentile(med,95):.2f}",
    f"Muestras aceptadas: {ok.sum()} de {len(ok)} ({ok.mean():.0%})"
    + ("" if ok.sum() >= N_MIN else f"  ATENCIÓN: menos de {N_MIN}, pocas para concluir"),
    f"  rechazadas por tasa baja (< {LIM[0]}): {(med < LIM[0]).sum()}; por tasa alta (> {LIM[1]}): {(med > LIM[1]).sum()}",
    "",
    f"Total entregado sin filtro (t/año): {pct(ent)}",
    f"Total entregado con C10   (t/año): {pct(ent[ok])}" if ok.sum() else "Ninguna muestra pasa",
    f"  mínimo y máximo con C10: {ent[ok].min():.1f} – {ent[ok].max():.1f}" if ok.sum() else "",
    "",
    f"Valor central del simulador v1.1: tasa mediana {med_c:.2f} kg/m²/año, total {tot_c:.1f} t/año, "
    + ("DENTRO" if LIM[0] <= med_c <= LIM[1] else "FUERA") + " de la regla C10",
    "",
    "Parámetros: mediana en todas las muestras -> en las aceptadas (rango en el muestreo)",
]
for c in par.columns:
    v = par[c].to_numpy()
    lin.append(f"  {c:15s} {np.median(v):9.3g} -> {np.median(v[ok]) if ok.any() else float('nan'):9.3g}"
               f"   [{v.min():.3g} – {v.max():.3g}]")
(OUT / "resumen.txt").write_text("\n".join(lin), encoding="utf-8")
print("\n".join(lin))

d = par.copy()
d["tasa_mediana_lastre"] = med
d["total_entregado_t"] = ent
d["acepta_c10"] = ok
d.to_csv(OUT / "muestras_c10.csv", index=False, encoding="utf-8-sig")

# figura: tasa mediana frente al total, con la banda C10
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.axvspan(*LIM, color="#cfe3f3", label="Tasas medidas (C10)")
ax.scatter(med[~ok], ent[~ok], s=14, color="#9a9a9a", label="Rechazadas")
ax.scatter(med[ok], ent[ok], s=16, color="#1f5f99", label="Aceptadas")
ax.scatter([med_c], [tot_c], marker="*", s=140, color="#c0392b", label="Valor central v1.1")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Tasa mediana en la calzada de lastre (kg/m²/año)")
ax.set_ylabel("Sedimento entregado a las quebradas (t/año)")
ax.set_title("Muestras del simulador v1.1 frente a tasas medidas")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "tasa_vs_total_c10.png", dpi=150)
