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
