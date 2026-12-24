# %% [markdown]
# # 19. Sensibilidad de la validación cruzada y de la selección a los sujetos con imágenes repetidas
# Sin reentrenar. Usa las predicciones fuera de fold de los scripts 06 y 16 y las métricas del script 15.
# 1. Opción de sensibilidad del flujo actual: se retiran de la validación P1, P4, P25, P14 y P16 (sujetos con
#    copias en entrenamiento) y se recalculan las métricas del sistema, el Rank Sum de vectores y de
#    clasificadores, Friedman (W de Kendall) y Wilcoxon-Holm, igual que el script 07.
# 2. Selección que habría hecho el flujo sin las copias: los 12 vectores con los descriptores elegidos por el
#    script 15 (HOG 16x16, SIFT-BoVW + HOG 8x8, SIFT-BoVW + Sobel-Hist Global), validados sin las copias:
#    Rank Sum, Friedman y Wilcoxon-Holm de vectores (con LDA y con RF) y de clasificadores.
# 3. Sistema actual (otsu_resnet + HOG 8x8, LDA) frente al alternativo (otsu_resnet + SIFT-BoVW + HOG 8x8, RF):
#    Wilcoxon pareado en las 25 particiones sin las copias y diferencia de AUC en prueba con bootstrap por sujeto
#    (20 sujetos y sin P26, P13 y P27).
# 4. Etapa de descriptores sin las copias (script 15): Friedman con bloques fold x clasificador (MCC) y
#    Wilcoxon de HOG 8x8 frente a los candidatos que lo superan.
# Requiere los resultados de los scripts 06, 15 (resultados/11_sin_copias) y 16. Salida: resultados/15_sensibilidad_cv.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import config as C
from comun import (bootstrap_por_sujeto, friedman_iman_davenport, guardar_json, indice, log, metricas, rank_sum,
                   resumen_cv, wilcoxon_holm, y_todas)
from vectores import dimension_vector

COPIAS_VALIDACION = ['P1', 'P4', 'P25', 'P14', 'P16']
PRUEBA_REPETIDOS = ['P26', 'P13', 'P27']
SISTEMA, ALTERNATIVO = ('otsu_resnet + HOG 8x8', 'LDA'), ('otsu_resnet + SIFT-BoVW + HOG 8x8', 'RF')
out = C.DIR_RES / '15_sensibilidad_cv'
out.mkdir(parents=True, exist_ok=True)
ind = indice()


def separar(n):
    cuello, desc = n.split(' + ', 1)
    return desc, cuello


def calcular(df):
    filas = []
    for (v, c, r, f), g in df.groupby(['Vector', 'Clasificador', 'rep', 'fold']):
        m = metricas(g.y.values, (g.prob.values >= C.UMBRAL_DEFECTO).astype(int), g.prob.values)
        filas.append({'Vector': v, 'Clasificador': c, 'rep': r, 'fold': f, **m})
    d = pd.DataFrame(filas)
    d['particion'] = d.rep * 5 + d.fold
    return d


def pruebas(met, nombre, clfs_vectores):
    """Rank Sum, Friedman y Wilcoxon-Holm de vectores (por clasificador) y de clasificadores, como el script 07."""
    res = resumen_cv(met, ['Vector', 'Clasificador'])
    dims = {n: dimension_vector(*separar(n)) for n in res.Vector.unique()}
    rs_v = rank_sum(res, 'Vector', 'Clasificador', dimensiones=dims)
    rs_c = rank_sum(res, 'Clasificador', 'Vector')
    rs_v.to_csv(out / f'rank_sum_vectores_{nombre}.csv', index=False)
    rs_c.to_csv(out / f'rank_sum_clasificadores_{nombre}.csv', index=False)
    orden = rs_v.Vector.tolist()
    r = {'vector_1': orden[0], 'top3_vectores': orden[:3], 'rank_sum_top3': rs_v.rank_sum.head(3).tolist(),
         'clasificadores': rs_c.Clasificador.tolist(), 'rank_sum_clasificadores': rs_c.rank_sum.tolist(), 'vectores': {}}
    for clf in clfs_vectores:
        piv = met[met.Clasificador == clf].pivot_table(index='particion', columns='Vector', values='MCC')[orden]
        fr = friedman_iman_davenport(piv.values)
        wh = wilcoxon_holm(piv.values, orden, 0)
        wh.to_csv(out / f'wilcoxon_holm_vectores_{clf}_{nombre}.csv', index=False)
        r['vectores'][clf] = {'friedman_p': float(fr['p']), 'W': float(fr['W']),
                              'n_significativos_frente_al_primero': int(wh.significativo.sum()), 'de': len(wh)}
    oc = rs_c.Clasificador.tolist()
    pc = met.pivot_table(index=['particion', 'Vector'], columns='Clasificador', values='MCC')[oc]
    rangos = pc.rank(axis=1, ascending=False).groupby(level='particion').mean()
    medias = pc.groupby(level='particion').mean()
    fr = friedman_iman_davenport(-rangos.values)
    wc = wilcoxon_holm(medias.values, oc, 0)
    wc.to_csv(out / f'wilcoxon_holm_clasificadores_{nombre}.csv', index=False)
    r['clasificadores_friedman'] = {'p': float(fr['p']), 'W': float(fr['W'])}
    r['clasificadores_wilcoxon_holm'] = wc[['frente_a', 'mediana_dif', 'p', 'p_holm']].to_dict('records')
    return r, res


# %% predicciones fuera de fold: 12 vectores del script 06 y 4 del script 16
oof_o = pd.read_parquet(C.DIR_RES / '04_vectores' / 'cv_predicciones_fuera_de_fold.parquet')
nuevos = sorted((C.DIR_RES / '12_vectores_sin_copias' / '_por_vector').glob('*_oof.parquet'))
assert len(nuevos) == len(C.CUELLOS), 'faltan los resultados del script 16'
oof_n = pd.concat([pd.read_parquet(p) for p in nuevos]).rename(columns={'Candidato': 'Vector'})
for col in ['filename', 'sujeto']:
    oof_n[col] = ind[col].values[oof_n['fila']]
oof_n['y'] = y_todas()[oof_n['fila']]
oof = pd.concat([oof_o, oof_n[oof_o.columns]], ignore_index=True)

# control: con los 12 vectores y todos los sujetos se reproducen las métricas guardadas por el script 06
met_ref = pd.read_csv(C.DIR_RES / '04_vectores' / 'cv_metricas_por_particion.csv')
met_actual = calcular(oof_o)
cmp = met_actual.merge(met_ref, on=['Vector', 'Clasificador', 'rep', 'fold'], suffixes=('', '_ref'))
control = float(np.nanmax(np.abs(cmp.MCC - cmp.MCC_ref)))
log('control (MCC, script 06):', control)

resumen = {'copias_fuera_de_validacion': COPIAS_VALIDACION, 'control_mcc_script06': control}
sin = oof[~oof.sujeto.isin(COPIAS_VALIDACION)]
met_sin = calcular(sin)

# %% 1. flujo actual, con y sin las copias en la validación
actuales = sorted(oof_o.Vector.unique())
resumen['flujo_actual'] = {}
for nombre, met in [('actual_todos', met_actual), ('actual_sin_copias', met_sin[met_sin.Vector.isin(actuales)])]:
    r, res = pruebas(met, nombre, ['LDA'])
    s = res[(res.Vector == SISTEMA[0]) & (res.Clasificador == SISTEMA[1])].iloc[0]
    r['sistema'] = {k: float(s[f'{k}_mean']) for k in ['AUC-ROC', 'MCC', 'F1', 'Sensibilidad', 'Especificidad']}
    r['sistema']['MCC_std'] = float(s['MCC_std'])
    resumen['flujo_actual'][nombre] = r

# %% 2. selección que habría hecho el flujo sin las copias
desc_sin = pd.read_json(C.DIR_RES / '11_sin_copias' / 'descriptores_seleccion_sin_copias.json',
                        typ='series')['seleccionados']['sin_copias']
contra = met_sin[met_sin.Vector.map(lambda n: separar(n)[0] in desc_sin)]
assert contra.Vector.nunique() == 12
r, res_contra = pruebas(contra, 'sin_copias_contrafactual', ['LDA', 'RF'])
resumen['descriptores_sin_copias'] = desc_sin
resumen['flujo_sin_copias'] = r

# %% 3. sistema actual frente al alternativo
a = met_sin[(met_sin.Vector == SISTEMA[0]) & (met_sin.Clasificador == SISTEMA[1])].set_index('particion')
b = met_sin[(met_sin.Vector == ALTERNATIVO[0]) & (met_sin.Clasificador == ALTERNATIVO[1])].set_index('particion').loc[a.index]
comp = {}
for m in ['AUC-ROC', 'MCC', 'F1']:
    comp[m] = {'sistema': float(a[m].mean()), 'alternativo': float(b[m].mean()),
               'mediana_dif': float((a[m] - b[m]).median()), 'p_wilcoxon': float(stats.wilcoxon(a[m], b[m]).pvalue)}
pru = pd.read_csv(C.DIR_RES / '04_vectores' / 'prueba_predicciones.csv')
A = pru[(pru.Vector == SISTEMA[0]) & (pru.Clasificador == SISTEMA[1])].set_index('filename')
B = pru[(pru.Vector == ALTERNATIVO[0]) & (pru.Clasificador == ALTERNATIVO[1])].set_index('filename').loc[A.index]
y_suj = dict(zip(ind.sujeto, ind.label))
for nombre, mask in [('prueba_20', np.ones(len(A), bool)), ('prueba_17', ~A.sujeto.isin(PRUEBA_REPETIDOS).values)]:
    pa, pb, yy, su = A.prob.values[mask], B.prob.values[mask], A.y.values[mask], A.sujeto.values[mask]
    idx = pd.Series(np.arange(len(yy))).groupby(su).indices

    def f(m):
        ii = np.concatenate([idx[s] for s in m])
        return np.array([roc_auc_score(yy[ii], pa[ii]) - roc_auc_score(yy[ii], pb[ii])])
    Bt = bootstrap_por_sujeto(su, y_suj, f)[:, 0]
    lo, hi = np.percentile(Bt, [2.5, 97.5])
    comp[nombre] = {'AUC_sistema': roc_auc_score(yy, pa), 'AUC_alternativo': roc_auc_score(yy, pb),
                    'dif_auc': roc_auc_score(yy, pa) - roc_auc_score(yy, pb), 'ic_inf': lo, 'ic_sup': hi}
resumen['sistema_vs_alternativo'] = {'sistema': ' / '.join(SISTEMA), 'alternativo': ' / '.join(ALTERNATIVO), **comp}

# %% 4. etapa de descriptores sin las copias
D = pd.read_csv(C.DIR_RES / '11_sin_copias' / 'descriptores_metricas_por_fold_sin_copias.csv')
rsd = pd.read_csv(C.DIR_RES / '11_sin_copias' / 'descriptores_rank_sum_sin_copias.csv')
orden = rsd.Candidato.tolist()
piv = D.pivot_table(index=['fold', 'Clasificador'], columns='Candidato', values='MCC')[orden]
fr = friedman_iman_davenport(piv.values)
pos = orden.index('HOG 8x8')
w = [{'frente_a': c, 'mediana_dif_HOG8x8_menos_otro': float((piv['HOG 8x8'] - piv[c]).median()),
      'p_wilcoxon': float(stats.wilcoxon(piv['HOG 8x8'], piv[c]).pvalue)} for c in orden[:pos]]
resumen['descriptores'] = {'bloques': int(len(piv)), 'friedman_p': float(fr['p']), 'W': float(fr['W']),
                           'posicion_HOG8x8': pos + 1, 'HOG8x8_frente_a_los_anteriores': w}

guardar_json(resumen, out / 'resumen.json')
log('listo:', out / 'resumen.json')
