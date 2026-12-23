# %% [markdown]
# # 15. Selección de descriptores sin los sujetos con imágenes repetidas (sensibilidad del script 03)
# NewHandPD contiene identificadores de pacientes con imágenes idénticas byte a byte (P1 = P4 = P25 y
# P14 = P16 en entrenamiento; P13 = P15 y los meandros de P9 = P27 entre entrenamiento y prueba;
# P2 = P26 en prueba). En la validación cruzada del script 03 una copia puede quedar en el fold de
# validación y otra en los de entrenamiento. Este script repite la selección de descriptores del
# script 03 (mismos 23 candidatos, misma configuración de BoVW, mismo cálculo) sin P4, P25 y P16, que
# se retiran del entrenamiento y de la validación de cada fold (se conserva una copia de cada grupo).
# El script 03 y sus resultados no se modifican.
#
# Se puede interrumpir y retomar: cada tarea (candidato x fold) se guarda al terminar en
# `<salida>/_parcial/` y al volver a ejecutarlo se salta lo ya hecho. Las tareas con HOG 4x4 corren
# cada una en un proceso aparte, que libera toda su memoria al terminar.
#
# Uso (desde la raíz del repositorio):
#   python scripts/15_descriptores_sin_copias.py --medir "HOG 4x4" 1   # memoria máxima de una tarea
#   python scripts/15_descriptores_sin_copias.py --control              # reproduce candidatos del 03
#   python scripts/15_descriptores_sin_copias.py                        # corrida completa (reanudable)
# La corrida completa evalúa los 23 candidatos dos veces en el mismo entorno: con todos los sujetos
# (referencia) y sin copias. Hace falta la referencia porque RF y XGB sobre bloques con PCA no se
# reproducen exactamente entre equipos (LDA y QDA sí); el efecto de las copias se mide entre las dos.
# Variables de entorno: TESIS_SALIDA_15 (carpeta de salida; por defecto resultados/11_sin_copias) y
# TESIS_N_JOBS (procesos para las tareas livianas).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config as C
import comun
import motor
from comun import guardar_json, indice, leer_json, log, rank_sum, resumen_cv, y_todas

SIN_COPIAS = ['P4', 'P25', 'P16']        # copias retiradas; se conservan P1 y P14
CONTROL = ['Sobel-Hist Global', 'HOG 16x16', 'SIFT-BoVW', 'SIFT-BoVW + HOG 8x8']
SALIDA = Path(os.environ.get('TESIS_SALIDA_15') or C.DIR_RES / '11_sin_copias')


# %% candidatos: idénticos al script 03
def candidatos_03():
    bovw = leer_json(C.DIR_RES / '01_bovw' / 'bovw_eleccion.json')

    def componente(nombre, en_fusion):
        if nombre in C.DESCRIPTORES_BOVW:
            d = nombre.split('-')[0]
            return {'tipo': 'bovw', 'desc': d, 'k': bovw[d]['k'], 'puntos': bovw[d]['puntos'],
                    'pnorm': en_fusion, 'grupo': 'descriptor'}
        return {'tipo': 'fijo', 'nombre': nombre, 'pca': en_fusion and nombre != 'Sobel-Hist Global',
                'grupo': 'descriptor'}

    cand = {}
    for n in C.DESCRIPTORES_BOVW + list(C.DESCRIPTORES_FIJOS):
        pasos = ['pnorm', 'scaler', 'pca'] if n in C.DESCRIPTORES_BOVW else ['scaler', 'pca']
        cand[n] = ([componente(n, False)], pasos)
    for par in C.FUSIONES:
        cand[' + '.join(par)] = ([componente(n, True) for n in par], ['scaler', 'pca'])
    return cand


def tareas():
    """Lista determinista de (candidato, fold) de la repetición 0 (folds base), como el script 03."""
    return [(n, f) for n in candidatos_03() for f in range(1, C.K_FOLDS + 1)]


def archivo(modo, nombre, fold):
    seguro = re.sub(r'[^A-Za-z0-9]+', '_', nombre).strip('_')
    return SALIDA / f'_parcial_{modo}' / f'{seguro}__f{fold}.csv'


# %% una tarea
def ejecutar(nombre, fold, modo):
    """Evalúa un candidato en un fold con los 4 clasificadores y guarda sus métricas.
    modo 'sin_copias' retira SIN_COPIAS de entrenamiento y validación; 'todos' y 'control' usan todos."""
    destino = archivo(modo, nombre, fold)
    if destino.exists():
        return
    comp, pasos = candidatos_03()[nombre]
    r, f, ent, val = next(p for p in comun.particiones(0) if p[1] == fold)
    motor.spw_entrenamiento = comun.spw_entrenamiento
    if modo == 'sin_copias':
        suj = indice()['sujeto'].values
        ent, val = ent[~np.isin(suj[ent], SIN_COPIAS)], val[~np.isin(suj[val], SIN_COPIAS)]
        # el peso de clases de XGBoost se calcula con el entrenamiento sin las copias
        tr = comun.filas_entrenamiento()
        y = y_todas()[tr[~np.isin(suj[tr], SIN_COPIAS)]]
        spw = float((y == 0).sum() / max(int((y == 1).sum()), 1))
        motor.spw_entrenamiento = lambda: spw
    filas, _ = motor._tarea_particion(nombre, comp, pasos, C.CLASIFICADORES, None, r, f, ent, val, False)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix('.tmp')
    pd.DataFrame(filas).assign(n_sujetos_val=len(set(indice()['sujeto'].values[val])),
                               n_sujetos_ent=len(set(indice()['sujeto'].values[ent]))).to_csv(tmp, index=False)
    tmp.replace(destino)


def memoria_maxima_gb():
    try:
        import resource  # Linux (Colab)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except ImportError:
        import psutil    # Windows
        return psutil.Process().memory_info().peak_wset / 2**30


def correr(modo, nombres):
    pend = [(n, f) for n, f in tareas() if n in nombres and not archivo(modo, n, f).exists()]
    cand = candidatos_03()
    pesadas = [t for t in pend if motor._es_pesado(cand[t[0]][0])]
    ligeras = [t for t in pend if t not in pesadas]
    log(f'{modo}: {len(pend)} tareas pendientes ({len(ligeras)} livianas, {len(pesadas)} con HOG 4x4)')
    if ligeras:
        Parallel(n_jobs=C.N_JOBS, verbose=5)(delayed(ejecutar)(n, f, modo) for n, f in ligeras)
    for i, (n, f) in enumerate(pesadas, 1):
        log(f'[{i}/{len(pesadas)}] {n}, fold {f} (proceso aparte)')
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--tarea', n, str(f), modo])
        if r.returncode != 0:
            log(f'la tarea {n}, fold {f} terminó con código {r.returncode}: volver a ejecutar para retomar')
            sys.exit(1)
        log(f'    {time.time() - t0:.0f} s')
    faltan = [(n, f) for n, f in tareas() if n in nombres and not archivo(modo, n, f).exists()]
    if faltan:
        log(f'faltan {len(faltan)} tareas: volver a ejecutar para retomar')
        sys.exit(1)
    return pd.concat([pd.read_csv(archivo(modo, n, f)) for n, f in tareas() if n in nombres], ignore_index=True)


# %% principal
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tarea', nargs=3, metavar=('CANDIDATO', 'FOLD', 'MODO'))
    ap.add_argument('--medir', nargs=2, metavar=('CANDIDATO', 'FOLD'))
    ap.add_argument('--control', action='store_true')
    a = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)

    if a.tarea:                                          # proceso hijo de una tarea pesada
        ejecutar(a.tarea[0], int(a.tarea[1]), a.tarea[2])
        sys.exit(0)

    if a.medir:                                          # memoria máxima de una tarea (se guarda)
        t0 = time.time()
        ejecutar(a.medir[0], int(a.medir[1]), 'sin_copias')
        log(f'{a.medir[0]}, fold {a.medir[1]}: {time.time() - t0:.0f} s; '
            f'memoria máxima del proceso = {memoria_maxima_gb():.2f} GB')
        sys.exit(0)

    ref = pd.read_csv(C.DIR_RES / '02_descriptores' / 'descriptores_metricas_por_fold.csv')
    clave = ['Candidato', 'Clasificador', 'rep', 'fold']

    if a.control:                                        # reproduce candidatos del script 03
        met = correr('control', CONTROL)
        cmp = met.merge(ref, on=clave, suffixes=('', '_ref'))
        assert len(cmp) == len(met)
        dif = {m: float((cmp[m] - cmp[f'{m}_ref']).abs().max()) for m in ['F1', 'MCC', 'AUC-ROC']}
        por_clf = cmp.assign(d=(cmp['MCC'] - cmp['MCC_ref']).abs()).groupby('Clasificador')['d'].max()
        log(f'control: diferencia máxima con el script 03 = {dif}')
        log(f'control: diferencia máxima del MCC por clasificador = {por_clf.round(6).to_dict()}')
        guardar_json({'candidatos': CONTROL, 'diferencia_maxima': dif,
                      'diferencia_mcc_por_clasificador': por_clf.to_dict(),
                      'reproduce': all(v < 1e-9 for v in dif.values())}, SALIDA / 'control_reproduccion.json')
        sys.exit(0 if all(v < 1e-9 for v in dif.values()) else 2)

    # corrida completa: primero con todos los sujetos (referencia en este mismo entorno, porque RF y XGB
    # con PCA no se reproducen exactamente entre equipos) y luego sin copias. Ambas se pueden retomar.
    todos = set(candidatos_03())
    met_t = correr('todos', todos)
    met_s = correr('sin_copias', todos)
    rs_ref = pd.read_csv(C.DIR_RES / '02_descriptores' / 'descriptores_rank_sum.csv')
    tablas, top = {}, {'script03': rs_ref['Candidato'].head(C.N_DESCRIPTORES_SELECCION).tolist()}
    for modo, met in [('todos', met_t), ('sin_copias', met_s)]:
        met.to_csv(SALIDA / f'descriptores_metricas_por_fold_{modo}.csv', index=False)
        res = resumen_cv(met, ['Candidato', 'Clasificador'])
        res.to_csv(SALIDA / f'descriptores_resumen_cv_{modo}.csv', index=False)
        rs = rank_sum(res, 'Candidato', 'Clasificador')
        rs.to_csv(SALIDA / f'descriptores_rank_sum_{modo}.csv', index=False)
        tablas[modo] = rs.set_index('Candidato')[['rank_sum', 'posicion']].add_suffix(f'_{modo}')
        top[modo] = rs['Candidato'].head(C.N_DESCRIPTORES_SELECCION).tolist()
    comp = pd.concat([rs_ref.set_index('Candidato')[['rank_sum', 'posicion']].add_suffix('_script03'),
                      tablas['todos'], tablas['sin_copias']], axis=1).sort_values('rank_sum_sin_copias')
    comp.to_csv(SALIDA / 'descriptores_rank_sum_comparacion.csv')
    print(comp.head(10).to_string())
    cmp = met_t.merge(ref, on=clave, suffixes=('', '_ref'))
    dif = cmp.assign(d=(cmp['MCC'] - cmp['MCC_ref']).abs()).groupby('Clasificador')['d'].max().to_dict()
    guardar_json({'sujetos_retirados': SIN_COPIAS, 'seleccionados': top,
                  'misma_seleccion_todos_vs_sin_copias': sorted(top['todos']) == sorted(top['sin_copias']),
                  'misma_seleccion_script03_vs_sin_copias': sorted(top['script03']) == sorted(top['sin_copias']),
                  'diferencia_mcc_todos_vs_script03_por_clasificador': dif},
                 SALIDA / 'descriptores_seleccion_sin_copias.json')
    log('seleccionados:', top)
