# %% [markdown]
# # 07. Pruebas estadísticas con bloques = particiones
# - Clasificadores: bloques = 25 particiones; en cada partición, rango medio de cada clasificador
#   sobre los 12 vectores (MCC). Friedman con Iman-Davenport, W de Kendall y Wilcoxon-Holm del
#   primero frente a los demás (sobre el MCC medio por partición).
# - Vectores: con el clasificador seleccionado fijo, bloques = 25 particiones y MCC del fold.
#   Friedman (12 vectores y 3 primeros), Wilcoxon-Holm del primero frente a los otros 11 y frente
#   al 2.º y 3.º. F1 como métrica secundaria.
# - p mínimo alcanzable con el nuevo N.
# - Verificación en prueba: Spearman entre el Rank Sum en CV y en prueba, posición del
#   seleccionado, p mínimo alcanzable en prueba (8 bloques).
# Requiere el script 06. Tiempo: segundos.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from scipy import stats

import config as C
from comun import (friedman_iman_davenport, guardar_json, log, metricas, p_minimo_alcanzable, rank_sum,
                   wilcoxon_holm)
from vectores import seleccion_sistema

d = C.DIR_RES / '04_vectores'
out = C.DIR_RES / '05_pruebas'
out.mkdir(parents=True, exist_ok=True)
met = pd.read_csv(d / 'cv_metricas_por_particion.csv')
met['particion'] = met['rep'].astype(str) + '-' + met['fold'].astype(str)
sel = seleccion_sistema()
rs_v = pd.read_csv(d / 'rank_sum_vectores.csv')
rs_c = pd.read_csv(d / 'rank_sum_clasificadores.csv')
orden_v, orden_c = rs_v['Vector'].tolist(), rs_c['Clasificador'].tolist()
filas_fr, wil = [], []


def registrar(nombre, M, nombres, primero=0, contra=None, metrica=C.METRICA_BLOQUES):
    fr = friedman_iman_davenport(M)
    filas_fr.append({'comparacion': nombre, 'metrica': metrica, 'N': fr['N'], 'k': fr['k'], 'chi2': fr['chi2'],
                     'F_ID': fr['F_ID'], 'p': fr['p'], 'W_kendall': fr['W'], 'significativo': fr['p'] < C.ALFA,
                     'primero': nombres[int(np.argmin(fr['rangos_promedio']))],
                     'rango_promedio_primero': float(np.min(fr['rangos_promedio']))})
    w = wilcoxon_holm(M, nombres, primero, contra)
    w.insert(0, 'comparacion', nombre)
    w.insert(1, 'metrica', metrica)
    w.insert(2, 'primero', nombres[primero])
    w['p_holm_minimo_alcanzable'] = p_minimo_alcanzable(M.shape[0], len(w))
    wil.append(w)


# %% clasificadores (bloques = particiones; rango medio sobre los 12 vectores en cada partición)
for m in (C.METRICA_BLOQUES, 'F1'):
    piv = met.pivot_table(index=['particion', 'Vector'], columns='Clasificador', values=m)[orden_c]
    rangos = piv.rank(axis=1, ascending=False).groupby(level='particion').mean()
    medias = piv.groupby(level='particion').mean()
    # Friedman sobre los rangos medios (mayor = mejor -> se usa el negativo del rango)
    fr_M = -rangos.values
    registrar(f'clasificadores (25 particiones, rango medio sobre 12 vectores)', fr_M, orden_c, 0, metrica=m)
    # Wilcoxon sobre el valor medio de la métrica por partición
    wil[-1] = wilcoxon_holm(medias.values, orden_c, 0)
    wil[-1].insert(0, 'comparacion', 'clasificadores (MCC medio por partición)' if m == 'MCC' else 'clasificadores (F1 medio por partición)')
    wil[-1].insert(1, 'metrica', m)
    wil[-1].insert(2, 'primero', orden_c[0])
    wil[-1]['p_holm_minimo_alcanzable'] = p_minimo_alcanzable(len(medias), len(orden_c) - 1)

# %% vectores con el clasificador seleccionado fijo
clf = sel['clasificador']
for m in (C.METRICA_BLOQUES, 'F1'):
    piv = met[met.Clasificador == clf].pivot_table(index='particion', columns='Vector', values=m)[orden_v]
    registrar(f'12 vectores ({clf}, 25 particiones)', piv.values, orden_v, 0, metrica=m)
    registrar(f'3 primeros vectores ({clf}, 25 particiones)', piv[orden_v[:3]].values, orden_v[:3], 0, metrica=m)

fr = pd.DataFrame(filas_fr)
wl = pd.concat(wil, ignore_index=True)
fr.to_csv(out / 'friedman.csv', index=False)
wl.to_csv(out / 'wilcoxon_holm.csv', index=False)
print(fr.to_string(index=False))
print(wl.to_string(index=False))

# %% verificación en el conjunto de prueba
pru = pd.read_csv(d / 'prueba_predicciones.csv')
filas = []
for (v, c), g in pru.groupby(['Vector', 'Clasificador']):
    mm = metricas(g['y'].values, (g['prob'].values >= C.UMBRAL_DEFECTO).astype(int), g['prob'].values)
    filas.append({'Vector': v, 'Clasificador': c, **{f'{k}_mean': mm[k] for k in C.METRICAS}})
mp = pd.DataFrame(filas)
mp.to_csv(out / 'prueba_metricas_umbral_05.csv', index=False)
rs_vp = rank_sum(mp, 'Vector', 'Clasificador')
rs_cp = rank_sum(mp, 'Clasificador', 'Vector')
cons_v = rs_v[['Vector', 'rank_sum', 'posicion']].merge(rs_vp[['Vector', 'rank_sum', 'posicion']], on='Vector',
                                                         suffixes=('_cv', '_prueba'))
rho, p_rho = stats.spearmanr(cons_v['posicion_cv'], cons_v['posicion_prueba'])
cons_c = rs_c[['Clasificador', 'rank_sum', 'posicion']].merge(rs_cp[['Clasificador', 'rank_sum', 'posicion']],
                                                               on='Clasificador', suffixes=('_cv', '_prueba'))
cons_v.to_csv(out / 'consistencia_vectores.csv', index=False)
cons_c.to_csv(out / 'consistencia_clasificadores.csv', index=False)
pos_v = int(cons_v.loc[cons_v.Vector == sel['vector'], 'posicion_prueba'].iloc[0])
pos_c = int(cons_c.loc[cons_c.Clasificador == clf, 'posicion_prueba'].iloc[0])

# pruebas en el conjunto de prueba (bloques = clasificador x métrica) e informe del p mínimo
filas_fr_prueba, wil_prueba = [], []
M_v = np.column_stack([mp[mp.Vector == v].set_index('Clasificador').loc[C.CLASIFICADORES, [f'{m}_mean' for m in C.METRICAS_RANK_SUM]].values.ravel()
                       for v in orden_v])
fr_v = friedman_iman_davenport(M_v)
w_v = wilcoxon_holm(M_v, orden_v, 0, contra=[1, 2])
M_c = np.column_stack([mp[mp.Clasificador == c].set_index('Vector').loc[orden_v, [f'{m}_mean' for m in C.METRICAS_RANK_SUM]].values.ravel()
                       for c in orden_c])
fr_c = friedman_iman_davenport(M_c)
w_c = wilcoxon_holm(M_c, orden_c, orden_c.index(clf))
verif = {'spearman_rho': rho, 'spearman_p': p_rho, 'consistente_vectores': bool(p_rho < C.ALFA and pos_v <= 3),
         'posicion_prueba_vector': pos_v, 'posicion_prueba_clasificador': pos_c,
         'consistente_clasificador': bool(pos_c <= 2),
         'friedman_vectores_prueba': {k: v for k, v in fr_v.items() if k != 'rangos_promedio'},
         'friedman_clasificadores_prueba': {k: v for k, v in fr_c.items() if k != 'rangos_promedio'},
         'p_holm_minimo_alcanzable_vectores_prueba': p_minimo_alcanzable(M_v.shape[0], 2),
         'p_holm_minimo_alcanzable_clasificadores_prueba': p_minimo_alcanzable(M_c.shape[0], 3),
         'p_minimo_bilateral_wilcoxon_con_4_diferencias': 2 / 2 ** 4}
w_v.to_csv(out / 'wilcoxon_vectores_prueba.csv', index=False)
w_c.to_csv(out / 'wilcoxon_clasificadores_prueba.csv', index=False)
guardar_json(verif, out / 'verificacion_prueba.json')
guardar_json({'p_holm_minimo_alcanzable': {
    'clasificadores_25_bloques_3_comparaciones': p_minimo_alcanzable(25, 3),
    'vectores_25_bloques_11_comparaciones': p_minimo_alcanzable(25, 11),
    'vectores_25_bloques_2_comparaciones': p_minimo_alcanzable(25, 2)}}, out / 'p_minimos.json')
log('verificación:', verif)
