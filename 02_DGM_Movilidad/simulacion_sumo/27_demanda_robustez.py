"""
Demandas de autos -10 % y +10 % para la prueba de robustez (21_robustez.py).

Entrada: simulacion_sumo/calibracion/<escenario>_v2/demanda_final.rou.xml (demanda calibrada con 07_calibracion_conteos.py)
Proceso: -10 %: se queda con cada vehículo con probabilidad 0.9.
         +10 %: copia el 10 % de los vehículos, elegidos al azar, con id «<id>_x» y la misma ruta, saliendo entre 0 y
                60 s después que el original (sin pasar del final de la hora). Se ordena por hora de salida.
         Semilla fija (2026), para que se pueda reproducir. Mismo método que las demandas de la prueba del 26-10-2026
         (comprobado con esos archivos: 90 % / 110 % de los vehículos, copias «_x» con 0 a 60 s de retraso).
Salida:  calibracion/<escenario>_v2/demanda_final_dem90.rou.xml y demanda_final_dem110.rou.xml

Uso:  py simulacion_sumo/27_demanda_robustez.py [escenario]      (por defecto ambos)
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import random
import re
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parent
ESC = sys.argv[1] if len(sys.argv) > 1 else "ambos"
CARPETA = SIM / "calibracion" / f"{ESC}_v2"
texto = (CARPETA / "demanda_final.rou.xml").read_text(encoding="utf-8")

inicio = texto.index("<vehicle ")
fin = texto.rindex("</vehicle>") + len("</vehicle>")
cabeza, cuerpo, cola = texto[:inicio], texto[inicio:fin], texto[fin:]
vehiculos = re.findall(r"<vehicle .*?</vehicle>", cuerpo, flags=re.S)
salida = [float(re.search(r'depart="([\d.]+)"', v).group(1)) for v in vehiculos]
t_fin = max(salida)
print(f"vehículos en la demanda calibrada: {len(vehiculos)} (salidas de {min(salida):.0f} a {t_fin:.0f} s)")


def escribir(nombre, lista):
    lista = sorted(lista, key=lambda x: x[0])
    (CARPETA / nombre).write_text(cabeza + "\n    ".join(v for _, v in lista) + cola, encoding="utf-8")
    print(f"{nombre}: {len(lista)} vehículos ({100 * len(lista) / len(vehiculos):.1f} %)")


rng = random.Random(2026)
escribir("demanda_final_dem90.rou.xml", [(s, v) for s, v in zip(salida, vehiculos) if rng.random() < 0.9])

rng = random.Random(2026)
extra = []
for s, v in zip(salida, vehiculos):
    if rng.random() < 0.1:
        s2 = min(round(s + rng.uniform(0, 60), 2), t_fin)
        v2 = re.sub(r'id="([^"]+)"', r'id="\1_x"', v, count=1)
        v2 = re.sub(r'depart="[\d.]+"', f'depart="{s2:.2f}"', v2, count=1)
        extra.append((s2, v2))
escribir("demanda_final_dem110.rou.xml", list(zip(salida, vehiculos)) + extra)
