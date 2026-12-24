# %% [markdown]
# # 17. Sensibilidad del conjunto de prueba a los sujetos con imágenes repetidas
# P26 repite las imágenes de P2 (ambos en prueba); P13 repite las de P15 y P27 los meandros de P9 (P15 y P9 en
# entrenamiento). Sin reentrenar, se recalcula todo lo de prueba con los 20 sujetos y sin P26, P13 y P27 (17):
# 1. métricas por imagen del vector seleccionado con los 4 clasificadores, umbral 0,5 y de Youden, IC 95 %
#    por bootstrap por sujeto (1000 remuestreos, semilla 42), igual que el script 08;
# 2. desempeño por sujeto (probabilidad media por sujeto);
# 3. orden de los 12 vectores por AUC de prueba con el clasificador seleccionado;
# 4. ablación por grupos (script 09) y modelo de solo edad (LDA), con la diferencia sistema - edad.
# Control: con los 20 sujetos se reproducen las cifras guardadas por los scripts 08 y 09.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from comun import (bloque_clinico, bootstrap_por_sujeto, filas_entrenamiento, filas_prueba, guardar_json, indice,
                   leer_json, log, metricas, y_todas)
from vectores import seleccion_sistema

REPETIDOS = ['P26', 'P13', 'P27']
out = C.DIR_RES / '13_sensibilidad_prueba'
out.mkdir(parents=True, exist_ok=True)
ind = indice()
y = y_todas()
sel = seleccion_sistema()
V, CLF = sel['vector'], sel['clasificador']
umb = leer_json(C.DIR_RES / '06_evaluacion_final' / 'umbral_youden.json')['youden_por_clasificador']
pru = pd.read_csv(C.DIR_RES / '04_vectores' / 'prueba_predicciones.csv')
abl = pd.read_csv(C.DIR_RES / '07_control_edad' / 'ablacion_predicciones_prueba.csv')
y_suj = dict(zip(ind['sujeto'], ind['label']))

# modelo de solo edad (LDA), igual que el script 09
te, tr = filas_prueba(), filas_entrenamiento()
edad = bloque_clinico()[:, [C.COLUMNAS_CLINICAS.index('AGE')]]
p_edad = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()).fit(edad[tr], y[tr]).predict_proba(edad[te])[:, 1]
edad_df = pd.DataFrame({'filename': ind['filename'].values[te], 'sujeto': ind['sujeto'].values[te], 'y': y[te],
                        'prob': p_edad})


def boot(g, f):
    """IC 95 % por bootstrap por sujeto (estratificado por clase) de f(filas)."""
    g = g.reset_index(drop=True)
    idx = g.groupby('sujeto').indices
    B = bootstrap_por_sujeto(g['sujeto'].values, y_suj, lambda m: np.atleast_1d(f(g, np.concatenate([idx[s] for s in m]))))
    return np.percentile(B, [2.5, 97.5], axis=0)


def met_ic(g, u):
    base = metricas(g.y.values, (g.prob.values >= u).astype(int), g.prob.values)
    lo, hi = boot(g, lambda d, ii: np.array([metricas(d.y.values[ii], (d.prob.values[ii] >= u).astype(int),
                                                      d.prob.values[ii])[k] for k in C.METRICAS]))
    fila = {k: base[k] for k in ['TP', 'FP', 'TN', 'FN']}
    for j, k in enumerate(C.METRICAS):
        fila[k], fila[f'{k}_ic_inf'], fila[f'{k}_ic_sup'] = base[k], lo[j], hi[j]
    return fila


def dif_auc(a, b):
    a = a.set_index('filename'); b = b.set_index('filename').loc[a.index]
    g = pd.DataFrame({'sujeto': a.sujeto.values, 'y': a.y.values, 'pa': a.prob.values, 'pb': b.prob.values})
    f = lambda d, ii: roc_auc_score(d.y.values[ii], d.pa.values[ii]) - roc_auc_score(d.y.values[ii], d.pb.values[ii])
    base = f(g, np.arange(len(g)))
    lo, hi = boot(g, f)
    return base, float(lo[0]), float(hi[0])


def por_sujeto(g, u):
    s = g.groupby('sujeto').agg(prob=('prob', 'mean'), y=('y', 'first'))
    pred = (s.prob >= u).astype(int)
    tp = int(((pred == 1) & (s.y == 1)).sum()); fn = int(((pred == 0) & (s.y == 1)).sum())
    tn = int(((pred == 0) & (s.y == 0)).sum()); fp = int(((pred == 1) & (s.y == 0)).sum())
    return {'sujetos_EP': tp + fn, 'sujetos_sanos': tn + fp, 'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
            'Sensibilidad': tp / (tp + fn), 'Especificidad': tn / (tn + fp), 'AUC_por_sujeto': roc_auc_score(s.y, s.prob)}


conjuntos = {'todos': lambda d: d, 'sin_repetidos': lambda d: d[~d.sujeto.isin(REPETIDOS)]}
f_met, f_suj, f_vec, f_abl, f_edad = [], [], [], [], []
for nombre, filtro in conjuntos.items():
    log('==', nombre)
    pv = filtro(pru[pru.Vector == V])
    for c, g in pv.groupby('Clasificador'):
        for nu, u in (('0,5', C.UMBRAL_DEFECTO), ('youden', umb[c])):
            f_met.append({'conjunto': nombre, 'Clasificador': c, 'umbral': nu, 'n_sujetos': g.sujeto.nunique(),
                          'n_imagenes': len(g), **met_ic(g, u)})
            f_suj.append({'conjunto': nombre, 'Clasificador': c, 'umbral': nu, **por_sujeto(g, u)})
    # orden de los vectores por AUC de prueba (clasificador seleccionado)
    for v, g in filtro(pru[pru.Clasificador == CLF]).groupby('Vector'):
        f_vec.append({'conjunto': nombre, 'Vector': v, 'AUC': roc_auc_score(g.y, g.prob),
                      'MCC': metricas(g.y.values, (g.prob.values >= 0.5).astype(int), g.prob.values)['MCC']})
    # ablación
    sis = pv[pv.Clasificador == CLF]
    for var, g in filtro(abl).groupby('variante'):
        m = met_ic(g, C.UMBRAL_DEFECTO)
        d, lo, hi = dif_auc(sis, g)
        f_abl.append({'conjunto': nombre, 'variante': var, 'AUC': m['AUC-ROC'], 'AUC_ic_inf': m['AUC-ROC_ic_inf'],
                      'AUC_ic_sup': m['AUC-ROC_ic_sup'], 'MCC': m['MCC'],
                      'dif_auc_sistema_menos_variante': d, 'dif_ic_inf': lo, 'dif_ic_sup': hi})
    # solo edad
    ge = filtro(edad_df)
    m = met_ic(ge, C.UMBRAL_DEFECTO)
    d, lo, hi = dif_auc(sis, ge)
    f_edad.append({'conjunto': nombre, 'AUC_edad': m['AUC-ROC'], 'AUC_ic_inf': m['AUC-ROC_ic_inf'],
                   'AUC_ic_sup': m['AUC-ROC_ic_sup'], 'MCC_edad': m['MCC'],
                   'dif_auc_sistema_menos_edad': d, 'dif_ic_inf': lo, 'dif_ic_sup': hi})

met = pd.DataFrame(f_met); suj = pd.DataFrame(f_suj); ab = pd.DataFrame(f_abl); ed = pd.DataFrame(f_edad)
vec = pd.DataFrame(f_vec)
vec['orden'] = vec.groupby('conjunto')['AUC'].rank(ascending=False, method='min').astype(int)
vec = vec.sort_values(['conjunto', 'orden'])
for df, n in [(met, 'metricas_prueba'), (suj, 'por_sujeto'), (vec, 'orden_vectores'), (ab, 'ablacion'),
              (ed, 'solo_edad')]:
    df.to_csv(out / f'{n}.csv', index=False)

# control con los 20 sujetos frente a lo guardado
ref08 = pd.read_csv(C.DIR_RES / '06_evaluacion_final' / 'prueba_por_imagen_umbral_05.csv').set_index('Clasificador')
m20 = met[(met.conjunto == 'todos') & (met.umbral == '0,5')].set_index('Clasificador')
ref09 = pd.read_csv(C.DIR_RES / '07_control_edad' / 'piso_edad.csv')
a_edad_ref = ref09[(ref09.entrada == 'solo edad') & (ref09.modelo == 'LDA')].AUC_prueba.iloc[0]
control = {'max_dif_metricas_08': float(np.nanmax(np.abs(m20[C.METRICAS].values - ref08.loc[m20.index, C.METRICAS].values))),
           'max_dif_ic_auc_08': float(np.nanmax(np.abs(m20[['AUC-ROC_ic_inf', 'AUC-ROC_ic_sup']].values
                                                       - ref08.loc[m20.index, ['AUC-ROC_ic_inf', 'AUC-ROC_ic_sup']].values))),
           'dif_auc_edad_09': float(abs(ed[ed.conjunto == 'todos'].AUC_edad.iloc[0] - a_edad_ref))}
guardar_json({'retirados': REPETIDOS, 'vector': V, 'clasificador': CLF, 'control': control}, out / 'resumen.json')
log('control:', control)
pd.set_option('display.width', 250)
print(met[met.Clasificador == CLF][['conjunto', 'umbral', 'n_sujetos', 'AUC-ROC', 'AUC-ROC_ic_inf', 'AUC-ROC_ic_sup',
                                    'MCC', 'MCC_ic_inf', 'MCC_ic_sup', 'Sensibilidad', 'Especificidad', 'F1']].round(3).to_string(index=False))
print(met[met.umbral == '0,5'][['conjunto', 'Clasificador', 'AUC-ROC', 'AUC-ROC_ic_inf', 'AUC-ROC_ic_sup', 'MCC']].round(3).to_string(index=False))
print(suj[suj.Clasificador == CLF].round(3).to_string(index=False))
print(vec.pivot(index='Vector', columns='conjunto', values=['AUC', 'orden']).round(3).sort_values(('orden', 'todos')).to_string())
print(ab.round(3).to_string(index=False))
print(ed.round(3).to_string(index=False))

# %% 5. consistencia CV-prueba (script 07) y corrección de la ablación (script 12), con y sin los repetidos
from scipy import stats  # noqa: E402
from comun import rank_sum  # noqa: E402

rs_v_cv = pd.read_csv(C.DIR_RES / '04_vectores' / 'rank_sum_vectores.csv')
rs_c_cv = pd.read_csv(C.DIR_RES / '04_vectores' / 'rank_sum_clasificadores.csv')
dif_cv = pd.read_csv(C.DIR_RES / '07_control_edad' / 'ablacion_diferencias.csv').set_index('variante')
GRUPO_QUITADO = {'cuello + descriptor (sin clínicas)': 'clínico', 'cuello + clínicas': 'descriptor',
                 'descriptor + clínicas': 'cuello'}


def holm(p):
    p = np.asarray(p, dtype=float); orden = np.argsort(p); m = len(p); ajust = np.empty(m); acc = 0.0
    for k, i in enumerate(orden):
        acc = max(acc, min(1.0, (m - k) * p[i])); ajust[i] = acc
    return ajust


f_cons, f_corr = [], []
for nombre, filtro in conjuntos.items():
    filas = []
    for (v, c), g in filtro(pru).groupby(['Vector', 'Clasificador']):
        mm = metricas(g['y'].values, (g['prob'].values >= C.UMBRAL_DEFECTO).astype(int), g['prob'].values)
        filas.append({'Vector': v, 'Clasificador': c, **{f'{k}_mean': mm[k] for k in C.METRICAS}})
    mp = pd.DataFrame(filas)
    rs_vp, rs_cp = rank_sum(mp, 'Vector', 'Clasificador'), rank_sum(mp, 'Clasificador', 'Vector')
    cv = rs_v_cv[['Vector', 'posicion']].merge(rs_vp[['Vector', 'posicion']], on='Vector', suffixes=('_cv', '_prueba'))
    rho, p_rho = stats.spearmanr(cv.posicion_cv, cv.posicion_prueba)
    f_cons.append({'conjunto': nombre, 'spearman_rho': rho, 'spearman_p': p_rho,
                   'posicion_prueba_vector': int(rs_vp.loc[rs_vp.Vector == V, 'posicion'].iloc[0]),
                   'posicion_prueba_clasificador': int(rs_cp.loc[rs_cp.Clasificador == CLF, 'posicion'].iloc[0]),
                   'orden_clasificadores_prueba': rs_cp.Clasificador.tolist()})
    # corrección de la ablación
    pa = filtro(abl)
    variantes = list(dict.fromkeys(pa.variante))
    ref = pa[pa.variante == 'vector completo'].reset_index(drop=True)
    yy, su = ref.y.values, ref.sujeto.values
    idx = {s: np.where(su == s)[0] for s in np.unique(su)}
    prob = {v: pa[pa.variante == v].prob.values for v in variantes}
    for v in variantes:
        assert (pa[pa.variante == v].filename.values == ref.filename.values).all()
    B = bootstrap_por_sujeto(su, y_suj, lambda m: np.array(
        [roc_auc_score(yy[np.concatenate([idx[s] for s in m])], prob[v][np.concatenate([idx[s] for s in m])])
         for v in variantes]))
    fc = []
    for v in dif_cv.index:
        D = B[:, variantes.index('vector completo')] - B[:, variantes.index(v)]
        lo, hi = np.percentile(D, [2.5, 97.5])
        fc.append({'conjunto': nombre, 'variante': v, 'grupo_quitado': GRUPO_QUITADO.get(v),
                   'dif_auc_prueba': roc_auc_score(yy, prob['vector completo']) - roc_auc_score(yy, prob[v]),
                   'ic_inf': lo, 'ic_sup': hi, 'p_bootstrap': min(1.0, 2 * min((D <= 0).mean(), (D >= 0).mean())),
                   'AUC_cv_mediana_dif': dif_cv.loc[v, 'AUC_cv_mediana_dif'], 'AUC_cv_p_holm': dif_cv.loc[v, 'AUC_cv_p_holm']})
    fc = pd.DataFrame(fc)
    fc['p_bootstrap_holm'] = holm(fc.p_bootstrap)
    ap = (fc.ic_inf > 1e-12) & (fc.AUC_cv_mediana_dif > 0) & (fc.AUC_cv_p_holm < C.ALFA)
    fc['aporta_post_hoc_auc'] = ap.where(fc.grupo_quitado.notna())
    f_corr.append(fc)
cons = pd.DataFrame(f_cons); corr = pd.concat(f_corr)
cons.to_csv(out / 'consistencia_cv_prueba.csv', index=False)
corr.to_csv(out / 'ablacion_correccion.csv', index=False)
ref05 = pd.read_json(C.DIR_RES / '05_pruebas' / 'verificacion_prueba.json', typ='series')
ref12 = pd.read_csv(C.DIR_RES / '07_control_edad' / 'ablacion_correccion_prueba.csv').set_index('variante')
c20 = corr[corr.conjunto == 'todos'].set_index('variante')
control.update({'dif_spearman_07': float(abs(cons.spearman_rho.iloc[0] - ref05['spearman_rho'])),
                'dif_p_bootstrap_holm_12': float(np.max(np.abs(c20.p_bootstrap_holm - ref12.loc[c20.index, 'p_bootstrap_holm'])))})
guardar_json({'retirados': REPETIDOS, 'vector': V, 'clasificador': CLF, 'control': control}, out / 'resumen.json')
log('control:', control)
print(cons.round(3).to_string(index=False))
print(corr.round(3).to_string(index=False))

# %% 6. subconjunto de 38 años o más (como el script 09), con y sin los repetidos
sis_all = pru[(pru.Vector == V) & (pru.Clasificador == CLF)].set_index('fila').loc[te]
mayores = edad[te, 0] >= C.EDAD_MINIMA_SUBCONJUNTO
f38 = []
for nombre, m in [('todos', mayores), ('sin_repetidos', mayores & ~np.isin(ind['sujeto'].values[te], REPETIDOS))]:
    f38.append({'conjunto': nombre, 'n_sujetos': int(len(set(ind['sujeto'].values[te][m]))),
                'AUC_sistema': roc_auc_score(y[te][m], sis_all.prob.values[m]),
                'AUC_solo_edad_LDA': roc_auc_score(y[te][m], p_edad[m])})
f38 = pd.DataFrame(f38)
f38.to_csv(out / 'subconjunto_38_o_mas.csv', index=False)
ref38 = pd.read_json(C.DIR_RES / '07_control_edad' / 'subconjunto_38_o_mas.json', typ='series')
control['dif_auc_38_09'] = float(abs(f38.AUC_sistema.iloc[0] - ref38['AUC_sistema_prueba']))
guardar_json({'retirados': REPETIDOS, 'vector': V, 'clasificador': CLF, 'control': control}, out / 'resumen.json')
log('control:', control)
print(f38.round(3).to_string(index=False))
