"""Paso 4, versión de prueba: qué medida poner en cada tramo de vía para reducir más sedimento con menos costo.

Usa el simulador del paso 3 (v1 por defecto: cumbe_paso3/tramos_sedimento.gpkg y muestras_sensibilidad.npz).
Decisión por tramo que entrega sedimento: ninguna medida, drenaje (D), vegetar el talud (T), lastre (L, solo caminos de
tierra) o sus combinaciones. Dos objetivos que se minimizan: sedimento entregado a las quebradas y costo.

Efecto de cada medida (valor central y rango, de la lectura de textos completos, referencias/texto_completo/):
  D  drenaje (C9, 14-12-2026): poner drenes transversales con la separación de Keller y Sherar, tabla 7.1 (L1); el
     efecto sale del tramo: entrega con esa separación (paso 3b) frente a la actual. Comprobación con la literatura (C5):
     −50 % del sedimento entregado del tramo (−28 a −80 %;
     R1594 Rivera 2009, Honduras: drenaje + compactación + bombeo −50 %; R0740 barras desviadoras en pistas de
     tierra, Irán: −28 a −79 % según su separación; R0441 cruces de cauce, Virginia: −37 a −80 %, con un cruce en
     que empeoró, −20 y −36 %)
  T  proteger el talud: −70 % del sedimento del talud (−56 a −90 %; R1580, talud de corte, Brasil: −65 a −90 %;
     R0783, talud de RELLENO con viruta, paja o diques de ramas, Irán: −56 a −73 %)
  L  lastre en camino de tierra: factor de superficie 1 → 0.2 (0.2 a 0.5; WARSEM tabla A-3). Ojo: en R1594 la grava
     añadida el segundo año no tuvo efecto medible; por eso el rango llega a 0.5.
Costos: UNIDADES RELATIVAS sin fuente todavía (decisión C4, provisional): D = 1 por tramo de 100 m; T = 1 por cada 150 m²
de talud; L = 3 por cada 500 m² de calzada. Se reemplazan con los precios unitarios de la Prefectura.

Métodos:
  1. Frente exacto con programación dinámica (el problema se separa por tramo: mochila de elección múltiple).
  2. NSGA-II (pymoo, como en el caso Cuenca), para comprobar que el método común llega al frente exacto.
  3. Reglas simples para comparar: (a) drenaje + talud en los 93 críticos; (b) los tramos que más entregan primero.
  4. Robustez: las soluciones del frente central se evalúan en 200 combinaciones del simulador y de la eficacia de las medidas;
     también por separado en las aceptadas por el filtro C10 (cumbe_paso3/filtro_c10/, paso 3c).
Salida: cumbe_paso4/ (frente.csv, comparacion.csv, robustez.csv, resumen.txt, frente.png, mapa_medidas.png)
Uso: py cumbe_paso4_optimizador.py [gen=2000] [entrega=v0|L50|L100|L200|Linf]  (otra entrega → cumbe_paso4/entrega_X/)
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize

BASE = Path(__file__).resolve().parent
# entrega=v1 (defecto: simulador v1, vía sin desfogues, C9), v0 (distancia en línea recta, cumbe_paso3/v0/) o
# L50 / L100 / L200 / Linf (recorrido desde el punto de descarga, paso 3b, con el agua corriendo como máximo esos m)
ENT = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("entrega=")), "v1")
OUT = BASE / "cumbe_paso4" / ("" if ENT == "v1" else f"entrega_{ENT}")
OUT.mkdir(exist_ok=True, parents=True)
VSIM = "v0" if ENT == "v0" else "v1.1"
GEN = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("gen=")), 2000))

EF = dict(D=0.50, T=0.70, L=0.2)                       # centrales; D = 0.50 solo como comprobación (C9)
EF_RANGO = dict(D=(0.28, 0.80), T=(0.56, 0.90), L=(0.2, 0.5))
COSTO = dict(D=1.0, T_por_m2=1 / 150, L_por_m2=3 / 500)

# ------------------------------------------------------------------ datos del simulador
P3 = BASE / "cumbe_paso3" / ("v0" if ENT == "v0" else "")
g = gpd.read_file(P3 / "tramos_sedimento.gpkg")
if ENT not in ("v0", "v1"):
    nueva = pd.read_csv(BASE / "cumbe_paso3b" / "tramos_descarga_talud.csv")[["id_tramo", f"f_entrega_{ENT}"]]
    g = g.drop(columns="f_entrega").merge(nueva.rename(columns={f"f_entrega_{ENT}": "f_entrega"}), on="id_tramo")
    g["entregado_kg"] = (g.calzada_kg + g.talud_kg) * g.f_entrega
g = g[g.entregado_kg > 0].reset_index(drop=True)
# C9: la medida D = drenes con la separación de Keller y Sherar, tabla 7.1 (L1). Entrega después de D: la del paso 3b
# con esa separación (media de las dos columnas de suelo; en la robustez, una mezcla al azar entre ambas)
tab = pd.read_csv(BASE / "cumbe_paso3b" / "tramos_descarga_talud.csv").set_index("id_tramo")
F_TAB_POCO = tab.f_entrega_Ltabla_poco_erosionable.reindex(g.id_tramo).fillna(0).to_numpy()
F_TAB_ERO = tab.f_entrega_Ltabla_erosionable.reindex(g.id_tramo).fillna(0).to_numpy()
mu = np.load(P3 / "muestras_sensibilidad.npz", allow_pickle=True)
pos = pd.Series(np.arange(len(mu["id_tramo"])), index=mu["id_tramo"])[g.id_tramo].to_numpy()
PROD_S = mu["calzada_producida"][:, pos] + mu["talud_producido"][:, pos]
if ENT in ("v0", "v1"):
    CALZ_S, TAL_S = mu["calzada_entregada"][:, pos], mu["talud_entregado"][:, pos]
else:
    CALZ_S = mu["calzada_producida"][:, pos] * g.f_entrega.to_numpy()
    TAL_S = mu["talud_producido"][:, pos] * g.f_entrega.to_numpy()
calz = (g.calzada_kg * g.f_entrega).to_numpy()
tal = (g.talud_kg * g.f_entrega).to_numpy()
tierra = (g.superficie_modelo == "TIERRA").to_numpy()
n = len(g)


def factor_drenaje(f_base, f_tab):
    """Fracción del sedimento entregado que queda tras poner drenes (nunca más que sin ellos)."""
    return np.where(f_base > 0, np.minimum(f_tab, f_base) / np.where(f_base > 0, f_base, 1), 1.0)


R_D = factor_drenaje(g.f_entrega.to_numpy(), 0.5 * (F_TAB_POCO + F_TAB_ERO))

# opciones por tramo: bits D (1), T (2), L (4); L solo en tierra
OPC = [o for o in range(8)]
NOMBRE = {0: "nada", 1: "D", 2: "T", 3: "D+T", 4: "L", 5: "L+D", 6: "L+T", 7: "L+D+T"}
costo_op = np.zeros((n, 8))
for o in OPC:
    costo_op[:, o] = (COSTO["D"] * bool(o & 1) + COSTO["T_por_m2"] * g.largo_m * g.H_talud_m * bool(o & 2)
                      + COSTO["L_por_m2"] * g.largo_m * g.W_m * bool(o & 4))
valido = np.ones((n, 8), bool)
valido[~tierra, 4:] = False


def sedimento_op(calz_, tal_, ef, r_d):
    """Sedimento entregado por tramo con cada opción (n × 8). r_d: fracción que queda con drenes (C9)."""
    s = np.zeros((len(calz_), 8))
    for o in OPC:
        c = calz_ * (ef["L"] if o & 4 else 1.0)
        t_ = tal_ * (1 - ef["T"] if o & 2 else 1.0)
        s[:, o] = (c + t_) * (r_d if o & 1 else 1.0)
    return s


SED = sedimento_op(calz, tal, EF, R_D)
EF_D_MODELO = 1 - (SED[:, 1].sum() / SED[:, 0].sum())   # efecto medio del drenaje que sale del modelo
SED[~valido] = np.inf
COS = np.where(valido, costo_op, np.inf)


# ------------------------------------------------------------------ 1. frente exacto (programación dinámica)
def frente_exacto(sed, cos, paso=0.05):
    cmax = np.nanmax(np.where(np.isfinite(cos), cos, 0), axis=1).sum()
    B = int(np.ceil(cmax / paso)) + 1
    ci = np.full(cos.shape, -1, int)
    fin = np.isfinite(cos)
    ci[fin] = np.round(cos[fin] / paso).astype(int)
    best = np.full(B, np.inf); best[0] = 0.0
    elec = np.zeros((len(sed), B), np.int8)
    for i in range(len(sed)):
        nuevo = np.full(B, np.inf); arg = np.zeros(B, np.int8)
        for o in OPC:
            if ci[i, o] < 0:
                continue
            k = ci[i, o]
            cand = np.full(B, np.inf); cand[k:] = best[:B - k] + sed[i, o]
            m = cand < nuevo
            nuevo[m] = cand[m]; arg[m] = o
        best, elec[i] = nuevo, arg
    # puntos no dominados y reconstrucción de las elecciones
    idx = [b for b in range(B) if np.isfinite(best[b]) and (b == 0 or best[b] < np.min(best[:b]) - 1e-9)]
    sols = []
    for b in idx:
        x, bb = np.zeros(len(sed), int), b
        for i in range(len(sed) - 1, -1, -1):
            x[i] = elec[i, bb]; bb -= ci[i, x[i]]
        sols.append(x)
    return np.array(sols)


def evaluar(X, sed=SED, cos=COS):
    r = np.arange(X.shape[1])
    return sed[r, X].sum(axis=1), cos[r, X].sum(axis=1)


X_ex = frente_exacto(SED, COS)
S_ex, C_ex = evaluar(X_ex)
S0 = SED[:, 0].sum()


# ------------------------------------------------------------------ 2. NSGA-II
class Prob(Problem):
    def __init__(self):
        super().__init__(n_var=n, n_obj=2, xl=0, xu=7, vtype=int)

    def _evaluate(self, X, out, *a, **k):
        X = np.round(X).astype(int)
        X = np.where(valido[np.arange(n), X], X, X & 3)      # repara: sin lastre fuera de los caminos de tierra
        s, c = evaluar(X)
        out["F"] = np.c_[s, c]


# población inicial con densidades variadas: el individuo k pone medida en una fracción k/(N-1) de los tramos (al azar);
# así la búsqueda cubre desde presupuestos chicos hasta grandes. No usa el frente exacto.
rng0 = np.random.default_rng(1)
POP = 100
X0 = np.zeros((POP, n), int)
for k in range(POP):
    m = rng0.random(n) < k / (POP - 1)
    X0[k, m] = rng0.integers(1, 8, m.sum())
X0 = np.where(valido[np.arange(n), X0], X0, X0 & 3)
res = minimize(Prob(), NSGA2(pop_size=POP, sampling=X0, crossover=TwoPointCrossover(),
                             mutation=PM(prob=2 / n, eta=3, vtype=float, repair=RoundingRepair()),
                             eliminate_duplicates=True), ("n_gen", GEN), seed=1, verbose=False)
F_ns = res.F


def brecha(F, S_ref, C_ref):
    """Para cada solución de NSGA-II: cuánto sedimento de más deja frente al frente exacto con igual o menor costo."""
    out = []
    for s, c in F:
        ok = C_ref <= c + 1e-9
        out.append((s - S_ref[ok].min()) / S0)
    return np.array(out)


br = brecha(F_ns, S_ex, C_ex)

# ------------------------------------------------------------------ 3. reglas simples
crit = g.en_los_3_pasos.to_numpy()
x_crit = np.where(crit, 3, 0)                              # drenaje + talud en los críticos que entregan
orden = np.argsort(-SED[:, 0])
reglas = []
for k in range(5, n + 1, 5):
    x = np.zeros(n, int); x[orden[:k]] = np.where(tierra[orden[:k]], 7, 3)
    s, c = evaluar(x[None])
    reglas.append(dict(regla="los que más entregan primero", n_tramos=k, costo=c[0], sedimento_kg=s[0]))
s, c = evaluar(x_crit[None])
reglas.append(dict(regla="drenaje + talud en los 93 críticos", n_tramos=int(crit.sum()), costo=c[0], sedimento_kg=s[0]))
reglas = pd.DataFrame(reglas)


def mejor_exacto_con_costo(c):
    ok = C_ex <= c + 1e-9
    j = np.argmin(np.where(ok, S_ex, np.inf))
    return j


comp = []
for r in reglas.itertuples():
    j = mejor_exacto_con_costo(r.costo)
    comp.append(dict(regla=r.regla, n_tramos=r.n_tramos, costo=r.costo, reduccion_regla=1 - r.sedimento_kg / S0,
                     reduccion_optima=1 - S_ex[j] / S0))
comp = pd.DataFrame(comp)
comp["veces_mas_reduccion"] = comp.reduccion_optima / comp.reduccion_regla
comp.to_csv(OUT / "comparacion.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 4. robustez
rng = np.random.default_rng(7)
PRESUP = [0.1, 0.25, 0.5]                                  # fracción del costo de hacerlo todo
c_todo = C_ex.max()
rob = []
C_CRIT = evaluar(x_crit[None])[1][0]
J_CRIT = mejor_exacto_con_costo(C_CRIT)                    # óptimo central con el costo de la regla de los críticos
# C10 (paso 3c): muestras del simulador aceptadas por las tasas medidas de lastre (solo para el simulador v1)
f_c10 = BASE / "cumbe_paso3" / "filtro_c10" / "muestras_c10.csv"
ACEPTA = (pd.read_csv(f_c10).acepta_c10.to_numpy() if (ENT == "v1" and f_c10.exists())
          else np.ones(CALZ_S.shape[0], bool))
for m_ in range(CALZ_S.shape[0]):
    ef = {k: rng.uniform(*v) for k, v in EF_RANGO.items()}
    u = rng.uniform()                                      # suelo: de poco erosionable (0) a erosionable (1)
    base_m = CALZ_S[m_] + TAL_S[m_]
    f_tab_m = (1 - u) * F_TAB_POCO + u * F_TAB_ERO
    r_d_m = np.clip(np.where(base_m > 0, PROD_S[m_] * f_tab_m / np.where(base_m > 0, base_m, 1), 1.0), 0, 1)
    sed_m = sedimento_op(CALZ_S[m_], TAL_S[m_], ef, r_d_m); sed_m[~valido] = np.inf
    s0 = sed_m[:, 0].sum()
    red_crit_opt = 1 - evaluar(X_ex[J_CRIT][None], sed_m)[0][0] / s0
    red_crit = 1 - evaluar(x_crit[None], sed_m)[0][0] / s0
    for p in PRESUP:
        j = mejor_exacto_con_costo(p * c_todo)
        s_cen = evaluar(X_ex[j][None], sed_m)[0][0]        # solución elegida con los valores centrales
        # regla: los que más entregan (según el central) hasta el mismo costo
        k = int(np.searchsorted(reglas[reglas.regla.str.startswith("los")].costo.to_numpy(), p * c_todo, side="right"))
        x = np.zeros(n, int); kk = max(5 * k, 0); x[orden[:kk]] = np.where(tierra[orden[:kk]], 7, 3)
        s_reg = evaluar(x[None], sed_m)[0][0]
        # óptimo con esta misma combinación (mochila resuelta de nuevo, rápida con greedy de eficiencia)
        rob.append(dict(muestra=m_, presupuesto=p, reduccion_solucion_central=1 - s_cen / s0,
                        reduccion_regla=1 - s_reg / s0, acepta_c10=bool(ACEPTA[m_]),
                        criticos_reduccion_optimo=red_crit_opt, criticos_reduccion_regla=red_crit))
rob = pd.DataFrame(rob)
rob.to_csv(OUT / "robustez.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 5. sensibilidad a los costos (C4 no tiene fuente)
def costos_con(fD=1, fT=1, fL=1):
    c = np.zeros((n, 8))
    for o in OPC:
        c[:, o] = (fD * COSTO["D"] * bool(o & 1) + fT * COSTO["T_por_m2"] * g.largo_m * g.H_talud_m * bool(o & 2)
                   + fL * COSTO["L_por_m2"] * g.largo_m * g.W_m * bool(o & 4))
    return np.where(valido, c, np.inf)


sens_c = []
for nombre, f in [("central", {}), ("drenaje ×3", dict(fD=3)), ("drenaje ÷3", dict(fD=1 / 3)), ("talud ×3", dict(fT=3)),
                  ("talud ÷3", dict(fT=1 / 3)), ("lastre ×3", dict(fL=3)), ("lastre ÷3", dict(fL=1 / 3))]:
    cos_v = costos_con(**f)
    Xv = frente_exacto(SED, cos_v, paso=0.1)
    Sv, Cv = evaluar(Xv, SED, cos_v)
    tot = Cv.max()
    fila = dict(variante=nombre, costo_total=tot)
    for p in PRESUP:
        j = np.argmin(np.where(Cv <= p * tot + 1e-9, Sv, np.inf))
        fila[f"reduccion_{int(p * 100)}"] = 1 - Sv[j] / S0
        fila[f"tramos_con_medida_{int(p * 100)}"] = int((Xv[j] > 0).sum())
    sc, cc_ = evaluar(x_crit[None], SED, cos_v)
    j = np.argmin(np.where(Cv <= cc_[0] + 1e-9, Sv, np.inf))
    fila["veces_frente_a_criticos"] = (1 - Sv[j] / S0) / (1 - sc[0] / S0)
    xs = np.zeros(n, int); xs[orden[:25]] = np.where(tierra[orden[:25]], 7, 3)
    sr, cr = evaluar(xs[None], SED, cos_v)
    j = np.argmin(np.where(Cv <= cr[0] + 1e-9, Sv, np.inf))
    fila["veces_frente_a_25_que_mas_entregan"] = (1 - Sv[j] / S0) / (1 - sr[0] / S0)
    sens_c.append(fila)
sens_c = pd.DataFrame(sens_c)
sens_c.to_csv(OUT / "sensibilidad_costos.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ salidas
fr = pd.DataFrame({"costo": C_ex, "sedimento_kg": S_ex, "reduccion": 1 - S_ex / S0})
for o in range(1, 8):
    fr[f"tramos_{NOMBRE[o]}"] = (X_ex == o).sum(axis=1)
fr.to_csv(OUT / "frente.csv", index=False, encoding="utf-8-sig")
# medida elegida en cada tramo según el presupuesto (2 % a 100 % del costo total), para el informe interactivo
sol = {"id_tramo": g.id_tramo.to_numpy()}
for k in range(2, 101, 2):
    sol[f"p{k:03d}"] = X_ex[mejor_exacto_con_costo(k / 100 * c_todo)]
pd.DataFrame(sol).to_csv(OUT / "soluciones_por_presupuesto.csv", index=False, encoding="utf-8-sig")

lin = [f"Optimizador de prueba, Cumbe ({pd.Timestamp.today():%d-%m-%Y}); entrega {ENT}; {n} tramos que entregan; "
       f"sin medidas {S0 / 1000:.1f} t/año (valores centrales del simulador {VSIM})",
       f"Costo de hacerlo todo: {c_todo:.0f} unidades relativas (decisión C4: costos provisionales sin fuente)",
       f"Drenaje (C9: drenes según Keller y Sherar, tabla 7.1): baja en promedio {EF_D_MODELO:.0%} el sedimento entregado "
       f"(literatura, C5: 28–80 %); por tramo, mediana {np.median(1 - R_D):.0%}", "",
       f"Frente exacto (programación dinámica): {len(fr)} soluciones",
       f"NSGA-II ({GEN} generaciones × {POP}): {len(F_ns)} soluciones; sedimento de más frente al exacto con igual costo: "
       f"mediana {np.median(br):.1%}, máximo {br.max():.1%} del total sin medidas", "", "Con presupuestos de:"]
for p in PRESUP:
    j = mejor_exacto_con_costo(p * c_todo)
    x = X_ex[j]
    lin.append(f"  {p:.0%} del costo total ({C_ex[j]:.0f} u.): reduce {1 - S_ex[j] / S0:.0%}; "
               + ", ".join(f"{NOMBRE[o]} {(x == o).sum()}" for o in range(1, 8) if (x == o).any())
               + f"; en tramos críticos {(crit & (x > 0)).sum()} de {(x > 0).sum()}")
lin += ["", "Frente a reglas simples (al mismo costo):"]
cc = comp[comp.regla.str.startswith("drenaje")].iloc[0]
lin.append(f"  Drenaje + talud en los críticos que entregan ({int(cc.n_tramos)} tramos, {cc.costo:.0f} u.): reduce "
           f"{cc.reduccion_regla:.0%}; la mejor solución con ese costo reduce {cc.reduccion_optima:.0%} "
           f"({cc.veces_mas_reduccion:.1f} veces más)")
for k in [10, 25, 50]:
    rr = comp[(comp.regla.str.startswith("los")) & (comp.n_tramos == k)].iloc[0]
    lin.append(f"  Los {k} que más entregan, todo en ellos ({rr.costo:.0f} u.): reduce {rr.reduccion_regla:.0%}; "
               f"óptimo {rr.reduccion_optima:.0%}")
lin += ["", f"Robustez ({CALZ_S.shape[0]} combinaciones del simulador y de la eficacia de las medidas):"]
for p in PRESUP:
    r = rob[rob.presupuesto == p]
    lin.append(f"  Presupuesto {p:.0%}: la solución elegida con los valores centrales reduce "
               f"{r.reduccion_solucion_central.quantile(.05):.0%} / {r.reduccion_solucion_central.median():.0%} / "
               f"{r.reduccion_solucion_central.quantile(.95):.0%} (p5 / p50 / p95); supera a la regla "
               f"«los que más entregan» en el {(r.reduccion_solucion_central > r.reduccion_regla).mean():.0%} de los casos")
r0 = rob[rob.presupuesto == PRESUP[0]]
lin.append(f"  Frente a la regla de los críticos (al costo de la regla): el óptimo central reduce × "
           f"{(r0.criticos_reduccion_optimo / r0.criticos_reduccion_regla).median():.1f} (mediana) y la supera en el "
           f"{(r0.criticos_reduccion_optimo > r0.criticos_reduccion_regla).mean():.0%} de los casos")
if ENT == "v1" and not ACEPTA.all():
    lin += ["", f"Robustez solo con las {ACEPTA.sum()} combinaciones aceptadas por C10 (tasas medidas de lastre; "
            "criterio fijado antes: la conclusión se sostiene si el óptimo gana en ≥ 90 % de ellas):"]
    for p in PRESUP:
        r = rob[(rob.presupuesto == p) & rob.acepta_c10]
        lin.append(f"  Presupuesto {p:.0%}: reduce {r.reduccion_solucion_central.quantile(.05):.0%} / "
                   f"{r.reduccion_solucion_central.median():.0%} / {r.reduccion_solucion_central.quantile(.95):.0%}; "
                   f"supera a «los que más entregan» en el {(r.reduccion_solucion_central > r.reduccion_regla).mean():.0%}")
    r = rob[(rob.presupuesto == PRESUP[0]) & rob.acepta_c10]
    lin.append(f"  Frente a la regla de los críticos: × {(r.criticos_reduccion_optimo / r.criticos_reduccion_regla).median():.1f}"
               f" (mediana), la supera en el {(r.criticos_reduccion_optimo > r.criticos_reduccion_regla).mean():.0%}")
lin += ["", "Sensibilidad a los costos (cada costo ×3 o ÷3; reducción con 10 / 25 / 50 % del costo total de esa variante;"
        " cuántas veces más reduce el óptimo que cada regla al mismo costo):"]
for r in sens_c.itertuples():
    lin.append(f"  {r.variante:11s}: {r.reduccion_10:.0%} / {r.reduccion_25:.0%} / {r.reduccion_50:.0%}; "
               f"× {r.veces_frente_a_criticos:.1f} frente a los críticos, × {r.veces_frente_a_25_que_mas_entregan:.2f} "
               f"frente a los 25 que más entregan")
(OUT / "resumen.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
print("\n".join(lin))

# figura del frente
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(C_ex, 100 * (1 - S_ex / S0), color="#1f4e9c", lw=2, label="Óptimo (programación dinámica)")
ax.scatter(F_ns[:, 1], 100 * (1 - F_ns[:, 0] / S0), s=10, color="#e07b00", label="NSGA-II", zorder=3)
rl = reglas[reglas.regla.str.startswith("los")]
ax.plot(rl.costo, 100 * (1 - rl.sedimento_kg / S0), color="#888888", ls="--", label="Regla: los que más entregan primero")
ax.scatter([cc.costo], [100 * cc.reduccion_regla], marker="s", color="#b0368f", s=40, zorder=4,
           label="Regla: drenaje + talud en los críticos")
ax.set_xlabel("Costo (unidades relativas, provisionales)"); ax.set_ylabel("Sedimento evitado (% del actual)")
ax.set_title(f"Cumbe: cuánto sedimento se evita según el presupuesto (prueba, simulador {VSIM})", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "frente.png", dpi=150); plt.close(fig)

# mapa de medidas con el 25 % del presupuesto
j = mejor_exacto_con_costo(0.25 * c_todo)
g["medida"] = [NOMBRE[o] for o in X_ex[j]]
todos = gpd.read_file(BASE / "cumbe_paso3" / "tramos_sedimento.gpkg")
fig, ax = plt.subplots(figsize=(8, 9))
todos.plot(ax=ax, color="#dddddd", lw=0.5)
COL = {"nada": "#bbbbbb", "D": "#1f78b4", "T": "#33a02c", "D+T": "#6a3d9a", "L": "#ff7f00", "L+D": "#e31a1c",
       "L+T": "#b15928", "L+D+T": "#000000"}
usadas = [k for k in COL if (g.medida == k).any()]
for k in usadas:
    g[g.medida == k].plot(ax=ax, color=COL[k], lw=2.4 if k != "nada" else 1)
ax.legend([Line2D([], [], color=COL[k], lw=3) for k in usadas], usadas, title="Medida (D drenaje, T talud, L lastre)",
          fontsize=7, title_fontsize=8, loc="lower right")
ax.set_axis_off()
ax.set_title(f"Cumbe: medidas elegidas con el 25 % del presupuesto (evita {1 - S_ex[j] / S0:.0%} del sedimento)\n"
             f"Prueba con costos relativos provisionales y el simulador {VSIM}", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "mapa_medidas.png", dpi=150); plt.close(fig)
