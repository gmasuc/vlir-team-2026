"""
Verificación 12: parte del tranvía por hora según datosmov (viajes por franja horaria y modo, 2025).

Sirve para la hipótesis «hora pico frente al día»: el criterio G-V2 compara el grafo (7:00-8:00) con la parte diaria
del tranvía del Escenario 0 (5.4 % de la demanda = validaciones Movilízate 2023). Con datosmov se ve si en la hora pico
el tranvía pesa más o menos que en el día.

Uso:    py verificacion/12_tranvia_por_hora.py
Salida: verificacion/resultados/12_tranvia_por_hora.csv
Autor:  Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "resultados"

if __name__ == "__main__":
    p = None
    for f in ["viajes_laborales.xlsx", "viajes_no_laborales.xlsx"]:
        d = pd.read_excel(BASE / "datos_originales" / f, index_col=0)
        d = d[d.Modo.isin(["Bus", "Tranvía"])].pivot_table(index="Franja Horaria", columns="Modo", values="Viajes",
                                                            aggfunc="sum")
        p = d if p is None else p.add(d, fill_value=0)
    p["tranvia_%"] = 100 * p["Tranvía"] / (p["Bus"] + p["Tranvía"])
    dia = p[["Bus", "Tranvía"]].sum()
    p.loc["día"] = [dia["Bus"], dia["Tranvía"], 100 * dia["Tranvía"] / dia.sum()]
    OUT.mkdir(exist_ok=True)
    p.round(2).to_csv(OUT / "12_tranvia_por_hora.csv", encoding="utf-8-sig")
    print(p.round(1).to_string())
    print(f"\n7:00-8:00: {p.loc[7, 'tranvia_%']:.1f} % · día: {p.loc['día', 'tranvia_%']:.1f} % "
          f"· razón hora pico / día: {p.loc[7, 'tranvia_%'] / p.loc['día', 'tranvia_%']:.2f}")
