"""
Prueba micro frente a meso en el Centro Histórico (criterios de aceptación de la línea base, partes 6c y 7b;
hipótesis H1 del registro: «la brecha del bus (72 % de lo observado) y los autos rápidos vienen del modo mesoscópico»).
Pedida por Pedro el 01-12-2026.

Diseño: la misma red recortada, la misma demanda y los mismos semáforos se simulan dos veces, una en modo
mesoscópico y otra en microscópico. La única diferencia es el modo, así que la diferencia de resultados es su efecto.
  1. red      : recorta la red del modelo adoptado (v2s_vel) al Centro Histórico más un margen (MARGEN_M); conserva los
                programas de SCATS coordinados y la prioridad del tranvía solo en los semáforos cuyas conexiones quedan
                idénticas; paradas en las calles que quedan.
  2. demanda  : de la corrida completa adoptada con rutas guardadas (09_buses.py ... jc paradas_salida rutas_salida →
                carpeta _rutas), cada vehículo que pasa por la zona entra a la red recortada en el borde, a la hora en que
                llegaba ahí, con su ruta real; los buses conservan sus paradas.
  3. correr   : meso (mismas opciones que el modelo adoptado: --mesosim --meso-junction-control) o micro; sin cambio de
                ruta cada 5 min en ambos, como el modelo adoptado (la ruta inicial es la que siguió en la corrida completa).
  4. comparar : velocidad del bus en el Centro Histórico (sin el margen), tiempos de los autos, demoras y teletransportes.

Uso (desde 02_DGM_Movilidad):
  py simulacion_sumo/26_prueba_micro_centro.py red
  py simulacion_sumo/26_prueba_micro_centro.py demanda
  py simulacion_sumo/26_prueba_micro_centro.py correr meso      |  correr micro
  py simulacion_sumo/26_prueba_micro_centro.py comparar
Salida: simulacion_sumo/micro_centro/
Autor: Pedro Luzuriaga Orellana - Universidad de Cuenca
"""
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd
import sumo
from shapely.geometry import LineString

sys.path.append(os.path.join(sumo.SUMO_HOME, "tools"))
import sumolib  # noqa: E402

SIM = Path(__file__).resolve().parent
BASE = SIM.parent
RED = SIM / "red"
OUT = SIM / "micro_centro"
OUT.mkdir(exist_ok=True)
NET_COMPLETA = RED / "cuenca_piloto_v2s_vel.net.xml"
NET = OUT / "centro.net.xml"
SEMAFOROS = RED / "semaforos_scats_coord_fases.add.xml"
ADOPTADA = SIM / "buses" / "calibrada_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc_rutas"
MARGEN_M = 300                      # margen alrededor del Centro Histórico, para que el borde no afecte la zona comparada
B, E = 7 * 3600, 8 * 3600           # hora de comparación
ENV = dict(os.environ, SUMO_HOME=sumo.SUMO_HOME)
BIN = Path(sumo.SUMO_HOME) / "bin"


def poligono_centro(margen=0):
    z = gpd.read_file(BASE / "datos" / "zonas" / "zonas_od_2025.gpkg")
    c = z[z.Zona.str.contains("Centro Historico", case=False)].to_crs(32717).geometry.union_all()
    return gpd.GeoSeries([c.buffer(margen)], crs=32717).to_crs(4326).iloc[0]


def aristas_en(net, poli):
    dentro = set()
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        if poli.intersects(LineString([net.convertXY2LonLat(x, y) for x, y in e.getShape()])):
            dentro.add(e.getID())
    return dentro


def conexiones_tls(net):
    """tls -> {índice: (carril desde, carril hacia)}"""
    return {tl.getID(): {i: tuple((a.getID(), b.getID()) for a, b, _ in c) for i, c in tl.getLinks().items()}
            for tl in net.getTrafficLights()}


def filtrar_tls(origen, destino, validos):
    n = 0
    with open(destino, "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for t in sumolib.xml.parse(str(origen), "tlLogic"):
            if t.id in validos:
                f.write(t.toXML("  "))
                n += 1
        f.write("</additional>\n")
    return n


def paso_red():
    net = sumolib.net.readNet(str(NET_COMPLETA), withPrograms=True)
    zona = aristas_en(net, poligono_centro(MARGEN_M))
    nucleo = aristas_en(net, poligono_centro(0)) & zona
    (OUT / "aristas_red.txt").write_text("\n".join(sorted(zona)))
    (OUT / "aristas_nucleo.txt").write_text("\n".join(sorted(nucleo)))
    r = subprocess.run([str(BIN / "netconvert"), "-s", str(NET_COMPLETA), "--keep-edges.input-file",
                        str(OUT / "aristas_red.txt"), "-o", str(NET), "--no-warnings"], env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr[-2000:])
    sub = sumolib.net.readNet(str(NET), withPrograms=True)
    c0, c1 = conexiones_tls(net), conexiones_tls(sub)
    iguales = {t for t in c1 if c0.get(t) == c1[t]}
    print(f"aristas: zona {len(zona)} (núcleo {len(nucleo)}); semáforos en la red recortada {len(c1)}, "
          f"con conexiones idénticas {len(iguales)}")
    n_s = filtrar_tls(SEMAFOROS, OUT / "semaforos.add.xml", iguales)
    n_t = filtrar_tls(ADOPTADA / "tranvia_prioridad.add.xml", OUT / "tranvia_prioridad.add.xml", iguales)
    carriles = {ln.getID() for e in sub.getEdges() for ln in e.getLanes()}
    n_p = 0
    with open(OUT / "paradas.add.xml", "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for s in sumolib.xml.parse(str(ADOPTADA / "paradas.add.xml"), "busStop"):
            if s.lane in carriles:
                f.write(s.toXML("  "))
                n_p += 1
        f.write("</additional>\n")
    perdidos = sorted(set(c1) - iguales)
    print(f"programas SCATS conservados {n_s}, prioridad tranvía {n_t}, paradas {n_p}")
    print(f"semáforos con programa generado por netconvert (borde de la red): {len(perdidos)}")
    nucleo_tls = {tl for tl in perdidos if any(sub.getEdge(e).getToNode().getID() in tl for e in nucleo if sub.hasEdge(e))}
    if nucleo_tls:
        print("  atención, alguno podría tocar el núcleo:", sorted(nucleo_tls)[:10])


def tramos(edges, zona):
    """índices [i, j) de los tramos seguidos de la ruta que están dentro de la zona"""
    out, i = [], None
    for k, e in enumerate(edges + [None]):
        if e is not None and e in zona:
            i = k if i is None else i
        elif i is not None:
            out.append((i, k)); i = None
    return out


def paso_demanda():
    zona = set((OUT / "aristas_red.txt").read_text().split())
    paradas_ruta = {}
    for r in sumolib.xml.parse(str(ADOPTADA / "buses.rou.xml"), "route"):
        paradas_ruta[r.id] = [s.busStop for s in (r.stop or [])]
    borde_parada = {s.id: s.lane.rsplit("_", 1)[0] for s in sumolib.xml.parse(str(ADOPTADA / "paradas.add.xml"), "busStop")}
    paradas_red = {s.id for s in sumolib.xml.parse(str(OUT / "paradas.add.xml"), "busStop")}
    tipos = {}
    for f in [ADOPTADA / "buses.rou.xml", SIM / "calibracion" / "ambos_v2" / "demanda_final.rou.xml"]:
        for t in sumolib.xml.parse(str(f), "vType"):
            tipos.setdefault(t.id, t.toXML("  "))
    veh, n_orig = [], 0
    for v in sumolib.xml.parse(str(ADOPTADA / "rutas.xml"), "vehicle"):
        r = v.route[-1]
        edges = r.edges.split()
        sal = [float(x) for x in (r.exitTimes or "").split()]
        n = len(sal)                        # sin hora de salida = no llegó a pasar por esa calle
        if n == 0:
            continue
        edges = edges[:n]
        usado = False
        for k, (i, j) in enumerate(tramos(edges, zona)):
            t0 = float(v.depart) if i == 0 else sal[i - 1]
            if not (6 * 3600 <= t0 < 9 * 3600):
                continue
            usado = True
            ruta = edges[i:j]
            paradas = ""
            if v.type in ("bus", "tranvia"):
                linea = v.id.rsplit(".", 1)[0]
                en_tramo = set(ruta)
                paradas = "".join(f'    <stop busStop="{p}" duration="10" parking="true"/>\n'
                                  for p in paradas_ruta.get(linea, []) if p in paradas_red and borde_parada[p] in en_tramo)
            llega = "" if j == n and j == len(r.edges.split()) else ' arrivalPos="max"'
            tipo = f' type="{v.type}"' if v.type else ""      # sin tipo = tipo por defecto de SUMO, como en la corrida completa
            veh.append((t0, f'  <vehicle id="{v.id}#{k}"{tipo} depart="{t0:.2f}" departLane="best" '
                            f'departSpeed="{"0" if i == 0 else "max"}"{llega}>\n    <route edges="{" ".join(ruta)}"/>\n'
                            f'{paradas}  </vehicle>\n'))
        n_orig += usado
    veh.sort(key=lambda x: x[0])
    with open(OUT / "demanda.rou.xml", "w", encoding="utf-8") as f:
        f.write("<routes>\n" + "".join(tipos.values()) + "".join(x for _, x in veh) + "</routes>\n")
    print(f"vehículos de la corrida completa que pasan por la zona (entrada 6:00-9:00): {n_orig}; tramos: {len(veh)}")


def paso_correr(modo):
    d = OUT / modo
    d.mkdir(exist_ok=True)
    nucleo = (RED / "aristas_centro.txt").read_text().split()
    with open(d / "aristas.add.xml", "w", encoding="utf-8") as f:
        f.write('<additional>\n'
                f'  <edgeData id="todos" file="aristas_todos.xml" begin="{B}" end="{E}"/>\n'
                f'  <edgeData id="buses" file="aristas_buses.xml" begin="{B}" end="{E}" vTypes="bus"/>\n'
                '</additional>\n')
    cmd = [BIN / "sumo", "-n", NET, "-r", OUT / "demanda.rou.xml",
           "-a", ",".join(str(x) for x in [OUT / "semaforos.add.xml", OUT / "tranvia_prioridad.add.xml",
                                           OUT / "paradas.add.xml", d / "aristas.add.xml"]),
           *(["--mesosim", "--meso-junction-control"] if modo == "meso" else []),
           # cambio de ruta durante el viaje, igual que el modelo adoptado (sin esto la hora pico colapsa; README §1)
           "--device.rerouting.probability", 1, "--device.rerouting.period", 300, "--device.rerouting.adaptation-steps", 18,
           "-b", 6 * 3600, "-e", 9 * 3600 + 1800, "--time-to-teleport", 300, "--ignore-route-errors", "--no-step-log",
           "--tripinfo-output", "viajes.xml", "--tripinfo-output.write-unfinished",
           "--vehroute-output", "rutas.xml", "--vehroute-output.exit-times", "--vehroute-output.last-route",
           "--vehroute-output.write-unfinished",
           "--stop-output", "paradas_salida.xml", "--summary-output", "resumen.xml", "--duration-log.statistics"]
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    with open(d / "sumo.log", "w") as log:
        rc = subprocess.run([str(x) for x in cmd], cwd=d, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    print(modo, "terminó con código", rc, "- ver", d / "sumo.log")
    print(f"aristas del núcleo para comparar: {len(nucleo)}")


def tiempos_nucleo(rutas_xml, nucleo, largo):
    """por vehículo: km y minutos dentro del núcleo (7:00-8:00 por hora de entrada al núcleo)"""
    filas = []
    for v in sumolib.xml.parse(str(rutas_xml), "vehicle"):
        # con cambio de ruta, la salida trae una distribución de rutas; la última es la que se siguió
        r = v.route[-1] if v.route else v.routeDistribution[0].route[-1]
        edges = r.edges.split()
        sal = [float(x) for x in (r.exitTimes or "").split()]
        if -1.0 in sal:                     # vehículos que no terminaron: solo las calles ya recorridas
            sal = sal[:sal.index(-1.0)]
        km = mins = 0.0
        t_in = None
        for i, e in enumerate(edges[:len(sal)]):
            if e not in nucleo:
                continue
            t0 = float(v.depart) if i == 0 else sal[i - 1]
            if i == 0:
                continue                    # el primer tramo empieza a mitad de calle: no se cuenta
            t_in = t0 if t_in is None else t_in
            km += largo[e] / 1000
            mins += (sal[i] - t0) / 60
        if km > 0 and B <= t_in < E:
            filas.append({"id": v.id, "tipo": v.type, "km": km, "min": mins})
    return pd.DataFrame(filas)


def paso_comparar():
    net = sumolib.net.readNet(str(NET))
    largo = {e.getID(): e.getLength() for e in net.getEdges()}
    nucleo = set((RED / "aristas_centro.txt").read_text().split()) & set(largo)
    res = []
    fuentes = {"meso red completa (adoptada)": ADOPTADA / "rutas.xml",
               "meso red recortada": OUT / "meso" / "rutas.xml", "micro red recortada": OUT / "micro" / "rutas.xml"}
    detalle = {}
    for nombre, f in fuentes.items():
        log = f.parent / "sumo.log"
        if not f.exists() or not log.exists() or "Performance" not in log.read_text(errors="ignore"):
            print("falta o no terminó:", f); continue
        t = tiempos_nucleo(f, nucleo, largo)
        detalle[nombre] = t
        for grupo, g in [("bus", t[t.tipo == "bus"]), ("auto", t[t.tipo == "auto"]), ("todos menos bus y tranvía",
                                                                                    t[~t.tipo.isin(["bus", "tranvia"])])]:
            res.append({"corrida": nombre, "grupo": grupo, "vehiculos": len(g), "km_en_nucleo": round(g.km.sum(), 1),
                        "kmh_nucleo": round(g.km.sum() / (g["min"].sum() / 60), 1) if len(g) else None,
                        "min_por_km": round(g["min"].sum() / g.km.sum(), 2) if len(g) else None})
    for modo in ("meso", "micro"):
        log = OUT / modo / "sumo.log"
        if log.exists():
            txt = log.read_text(errors="ignore")
            tel = next((l.split(":")[1].split("(")[0].strip() for l in txt.splitlines() if l.strip().startswith("Teleports")), "?")
            dur = next((l.split(":")[1].strip() for l in txt.splitlines() if l.strip().startswith("Duration:")), "?")
            print(f"{modo}: teletransportes {tel}, tiempo de cálculo {dur}")
    d = pd.DataFrame(res)
    d.to_csv(OUT / "comparacion.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False))
    # por ventana de 15 min de entrada al núcleo (6:00-7:00 solo hay buses: la demanda de autos empieza a las 7:00)
    global B, E
    filas = []
    for modo in ("meso", "micro"):
        f = OUT / modo / "rutas.xml"
        if not f.exists():
            continue
        for h in (6.0, 6.25, 6.5, 6.75, 7.0, 7.25, 7.5, 7.75, 8.0, 8.25):
            B, E = int(h * 3600), int(h * 3600) + 900
            t = tiempos_nucleo(f, nucleo, largo)
            for grupo, g in [("bus", t[t.tipo == "bus"] if len(t) else t), ("autos y motos", t[~t.tipo.isin(["bus", "tranvia"])] if len(t) else t)]:
                filas.append({"modo": modo, "entrada": f"{int(h)}:{int(h % 1 * 60):02d}", "grupo": grupo, "vehiculos": len(g),
                              "kmh_nucleo": round(g.km.sum() / (g["min"].sum() / 60), 1) if len(g) else None})
    B, E = 7 * 3600, 8 * 3600
    v = pd.DataFrame(filas)
    v.to_csv(OUT / "comparacion_ventanas.csv", index=False, encoding="utf-8-sig")
    print(v.pivot_table(index=["entrada"], columns=["grupo", "modo"], values="kmh_nucleo").to_string())


if __name__ == "__main__":
    paso = sys.argv[1] if len(sys.argv) > 1 else "red"
    if paso == "correr":
        paso_correr(sys.argv[2])
    else:
        {"red": paso_red, "demanda": paso_demanda, "comparar": paso_comparar}[paso]()
