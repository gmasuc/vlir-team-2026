"""
Arma la nota técnica (Markdown) con las subidas estimadas por parada, a partir de las salidas de
07_subidas_por_parada.py, para convertirla a PDF con analisis/informe/md_a_pdf.py.

Uso:  py optimizacion/08_nota_subidas_por_parada.py
      cd analisis/informe
      py md_a_pdf.py ../../optimizacion/subidas_por_parada/nota_subidas_por_parada.pdf
         ../../optimizacion/subidas_por_parada/nota_subidas_por_parada.md
         ../../optimizacion/subidas_por_parada/anexo_tabla_completa.md
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
OUT = AQUI / "subidas_por_parada"
t = pd.read_csv(OUT / "subidas_por_parada.csv", dtype={"parada": str})
con = pd.read_csv(OUT / "contraste_top10.csv")
total = int(t.subidas_h.sum())
tranvia = int(t[t.modo == "tranvía"].subidas_h.sum())
con_sub = int((t.subidas_h >= 1).sum())
top20 = round(100 * t.subidas_h.head(20).sum() / total)
total_txt, tranvia_txt = f"{total:,}".replace(",", " "), f"{tranvia:,}".replace(",", " ")


def miles(v):
    return f"{int(v):,}".replace(",", " ")


def fila(r):
    return f"| {r.puesto} | {r.nombre} | {r.lineas} | {miles(r.subidas_h)} | {miles(r.bajadas_h)} |"


cab = "| Puesto | Parada | Líneas que paran | Subidas por hora | Bajadas por hora |\n|---|---|---|---|---|"
top30 = "\n".join(fila(r) for r in t.head(30).itertuples())

filas_con = []
for r in con.itertuples():
    puesto = "—" if pd.isna(r.mejor_puesto_modelo) else f"{int(r.mejor_puesto_modelo)}"
    sub = "—" if pd.isna(r.subidas_h_modelo) else f"{int(r.subidas_h_modelo)}"
    validaciones = f"{r.validaciones_2023:,}".replace(",", " ")
    filas_con.append(f"| {r.puesto_2023} | {r.parada_2023} | {validaciones} | {r.paradas_del_modelo} | {puesto} | {sub} |")
tabla_con = "\n".join(filas_con)
dentro30 = int((con.mejor_puesto_modelo <= 30).sum())

nota = f"""# Subidas estimadas por parada de bus y tranvía en Cuenca

**Hora pico de la mañana (7:00–8:00), día laborable, red actual**

Proyecto VLIR-UOS TEAM 2026 «Science-Based Decision Support Tools for Sustainable Cities and the Environment», Universidad de Cuenca – KU Leuven. Nota técnica preparada por Pedro Luzuriaga Orellana, 11-11-2026.

## 1. Qué contiene esta nota

Una **estimación** de cuántos pasajeros suben y bajan en cada parada de bus y tranvía de Cuenca entre las 7:00 y las 8:00 de un día laborable. Sale del modelo de la red de transporte público que el proyecto construyó con datos oficiales.

**No es un conteo ni un registro de validaciones.** Sirve como referencia de la distribución de la demanda en la hora pico mientras no haya validaciones por parada más recientes que las de 2023. La tabla completa, con coordenadas, se entrega también en Excel (`subidas_por_parada.xlsx`).

## 2. Cómo se calculó

| Elemento | Fuente o regla |
|---|---|
| Viajes en transporte público de 7:00 a 8:00 | Matriz origen-destino y viajes por hora y modo (bus y tranvía) del portal de datos de movilidad, datosmov.cuenca.gob.ec, 2025 |
| Recorridos y paradas de cada línea | Recorrido de las rutas de transporte público, Cuenca en Datos (abril de 2026), ubicado con la capa de paradas de la DGM |
| Intervalo y velocidad de cada línea en hora pico | Escenario 0 de transporte público de la DGM (velocidad de operación observada) |
| Reparto de la velocidad a lo largo de cada línea | Simulación de tráfico del proyecto (SUMO): más lento en el centro, más rápido en las avenidas |
| Acceso a pie | La ciudad se divide en celdas de 500 m; cada celda camina a las paradas a menos de 600 m |
| Elección de ruta | Estrategias óptimas (Spiess y Florian, 1989): en una parada con varias líneas útiles, el pasajero sube a la primera que llega. Espera según el intervalo y su regularidad; 5 min de penalización por transbordo, valor usual en la literatura (Durán-Micco y Vansteenwegen, 2022) |

Cada subida cuenta una vez, **incluidas las de transbordo**, igual que una validación de tarjeta.

## 3. Resultados

- **{total_txt} subidas por hora** en {len(t)} paradas; {con_sub} tienen al menos una subida por hora.
- El **tranvía** recibe {tranvia_txt} subidas por hora ({100 * tranvia / total:.1f} %).
- Las **20 paradas con más subidas** concentran el {top20} % del total.

![Mapa de subidas estimadas por parada](mapa_subidas.png)

*Figura 1. Subidas estimadas por parada entre las 7:00 y las 8:00. Los números señalan las 10 paradas con más subidas.*

### Las 30 paradas con más subidas estimadas

{cab}
{top30}

*Las paradas con el mismo nombre son las de cada sentido o lado de la calle.*

## 4. Contraste con las validaciones de 2023

Las 10 paradas con más validaciones de la tarjeta Movilízate en 2023 (informe DGM 2025) se buscaron por nombre en el modelo. **Solo se comparan posiciones**, porque el dato de 2023 es anual y de todo el día, y la estimación es de una hora de la mañana.

| Puesto 2023 | Parada (2023) | Validaciones al año | Paradas del modelo con ese nombre | Mejor puesto en el modelo | Subidas por hora (modelo) |
|---|---|---|---|---|---|
{tabla_con}

**Lectura:**
- {dentro30} de las 10 paradas con más validaciones en 2023 están entre las 30 primeras del modelo. Feria Libre es la primera en ambos.
- Juan Jaramillo y Benigno Malo, CREA y Del Batán quedan mucho más abajo en el modelo. San Francisco no se encontró por nombre.
- Parte de la diferencia es esperable:
  - la estimación es solo de 7:00 a 8:00, y paradas con mucha actividad a otras horas (comercio, centro) pesan menos en la mañana;
  - la demanda del modelo es la de 2025.
- **Para un uso parada por parada, conviene contrastar con validaciones más recientes de esas paradas.**

## 5. Alcance y precauciones

- **Es una estimación del modelo.** Reproduce bien el reparto de pasajeros entre líneas: correlación de 0.80 con la demanda por línea del Escenario 0. El detalle por parada es menos preciso, como muestra la sección 4.
- **Tranvía:** el modelo le asigna el {100 * tranvia / total:.1f} % de las subidas, menos que el 5.4 % que resulta de la demanda por línea del Escenario 0. Sus paradas están subestimadas.
- **Inicio de recorrido:** la primera parada de un recorrido puede concentrar las subidas de las celdas cercanas y quedar sobreestimada. Por ejemplo, De los Cerezos y de la Colina, primera parada de la línea 13 en sentido Retorno, con 358 subidas y ninguna bajada.
- **Demanda fija:** no considera que la gente cambie de modo ni de hora de viaje.

## Anexo

La tabla completa de las {con_sub} paradas con al menos una subida por hora está en las páginas siguientes y en el archivo Excel.
"""
(OUT / "nota_subidas_por_parada.md").write_text(nota, encoding="utf-8")

anexo = "## Anexo: subidas estimadas por parada, 7:00–8:00 (todas las paradas con al menos una subida por hora)\n\n" \
        "| Puesto | Parada | Líneas que paran | Subidas por hora | Bajadas por hora |\n|---|---|---|---|---|\n" + \
        "\n".join(fila(r) for r in t[t.subidas_h >= 1].itertuples()) + "\n"
(OUT / "anexo_tabla_completa.md").write_text(anexo, encoding="utf-8")
print("nota y anexo escritos en", OUT)
