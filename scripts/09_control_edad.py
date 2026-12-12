# %% [markdown]
# # 09. Control de la edad y ablación por grupos
# 1. Piso de referencia: LDA y regresión logística con solo la edad y con las 3 clínicas, en CV
#    (25 particiones) y en prueba con IC por bootstrap por sujeto.
# 2. Diferencia de AUC en prueba (sistema - solo edad), pareada, con IC.
# 3. Ablación con el clasificador seleccionado, ajustado en cada variante (misma malla y criterio):
#    solo cuello de botella; solo descriptor; cuello + descriptor (sin clínicas); cuello + clínicas;
#    vector completo.
# 4. ¿El cuello de botella codifica la edad? Ridge que predice la edad desde el cuello de botella,
#    solo con sujetos sanos, folds por sujeto: R² y MAE (y MAE de predecir la media).
# 5. Subconjunto de 38 años o más (exploratorio): sujetos que quedan y AUC del sistema y de la edad.
# Requiere el script 06. Tiempo: 20 a 40 min (la ablación reajusta el clasificador).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from comun import (bloque_clinico, bloque_cuello, bootstrap_por_sujeto, filas_entrenamiento, filas_prueba,
                   guardar_json, indice, log, metricas, particiones, resumen_cv, y_todas)
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos
from vectores import componentes_vector, seleccion_sistema

out = C.DIR_RES / '07_control_edad'
out.mkdir(parents=True, exist_ok=True)
ind = indice()
y = y_todas()
sel = seleccion_sistema()
V, CLF, DESC, CUELLO = sel['vector'], sel['clasificador'], sel['descriptor'], sel['cuello']
pru = pd.read_csv(C.DIR_RES / '04_vectores' / 'prueba_predicciones.csv')
sist = pru[(pru.Vector == V) & (pru.Clasificador == CLF)].set_index('fila')
te = filas_prueba()
suj_te = ind['sujeto'].values[te]
y_suj = dict(zip(ind['sujeto'], ind['label']))
idx_te = pd.Series(np.arange(len(te))).groupby(suj_te).indices
clin = bloque_clinico()
edad = clin[:, [C.COLUMNAS_CLINICAS.index('AGE')]]


def auc_ic(prob, filas=te):
    yy = y[filas]
    base = roc_auc_score(yy, prob)
    B = bootstrap_por_sujeto(suj_te, y_suj, lambda m: np.array([roc_auc_score(yy[np.concatenate([idx_te[s] for s in m])],
                                                                               prob[np.concatenate([idx_te[s] for s in m])])]))
    lo, hi = np.percentile(B[:, 0], [2.5, 97.5])
    return base, lo, hi


# %% 1. piso de referencia (solo edad, 3 clínicas)
modelos_piso = {'LDA': lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
                'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
entradas = {'solo edad': edad, '3 clínicas': clin}
filas_cv, filas_te, probs_piso = [], [], {}
for nom_x, X in entradas.items():
    for nom_m, f in modelos_piso.items():
        for (r, k, ent, val) in particiones(None):
            m = f().fit(X[ent], y[ent])
            p = m.predict_proba(X[val])[:, 1]
            filas_cv.append({'entrada': nom_x, 'modelo': nom_m, 'rep': r, 'fold': k,
                             **metricas(y[val], (p >= 0.5).astype(int), p)})
        m = f().fit(X[filas_entrenamiento()], y[filas_entrenamiento()])
        p = m.predict_proba(X[te])[:, 1]
        probs_piso[(nom_x, nom_m)] = p
        a, lo, hi = auc_ic(p)
        mm = metricas(y[te], (p >= 0.5).astype(int), p)
        filas_te.append({'entrada': nom_x, 'modelo': nom_m, 'AUC_prueba': a, 'AUC_ic_inf': lo, 'AUC_ic_sup': hi,
                         'MCC_prueba': mm['MCC'], 'Especificidad_prueba': mm['Especificidad'],
                         'Sensibilidad_prueba': mm['Sensibilidad']})
cvp = resumen_cv(pd.DataFrame(filas_cv), ['entrada', 'modelo'])
piso = cvp.merge(pd.DataFrame(filas_te), on=['entrada', 'modelo'])
a, lo, hi = auc_ic(sist.loc[te, 'prob'].values)
piso = pd.concat([piso, pd.DataFrame([{'entrada': 'sistema seleccionado', 'modelo': CLF, 'AUC_prueba': a,
                                        'AUC_ic_inf': lo, 'AUC_ic_sup': hi}])], ignore_index=True)
piso.to_csv(out / 'piso_edad.csv', index=False)
print(piso[['entrada', 'modelo', 'AUC-ROC_mean', 'AUC_prueba', 'AUC_ic_inf', 'AUC_ic_sup']].to_string(index=False))

# %% 2. diferencia de AUC sistema - solo edad (pareada)
filas = []
p_sis = sist.loc[te, 'prob'].values
for nom_m in modelos_piso:
    p_e = probs_piso[('solo edad', nom_m)]
    base = roc_auc_score(y[te], p_sis) - roc_auc_score(y[te], p_e)

    def f(m):
        ii = np.concatenate([idx_te[s] for s in m])
        return np.array([roc_auc_score(y[te][ii], p_sis[ii]) - roc_auc_score(y[te][ii], p_e[ii])])
    B = bootstrap_por_sujeto(suj_te, y_suj, f)[:, 0]
    lo, hi = np.percentile(B, [2.5, 97.5])
    filas.append({'comparacion': f'sistema - solo edad ({nom_m})', 'dif_auc': base, 'ic_inf': lo, 'ic_sup': hi,
                  'supera_demostrablemente': bool(lo > 0)})
pd.DataFrame(filas).to_csv(out / 'diferencia_auc_sistema_edad.csv', index=False)
print(pd.DataFrame(filas).to_string(index=False))

# %% 3. ablación por grupos (clasificador seleccionado, reajustado en cada variante)
variantes = {'solo cuello de botella': dict(con_descriptor=False, con_cuello=True, con_clinico=False),
             'solo descriptor': dict(con_descriptor=True, con_cuello=False, con_clinico=False),
             'cuello + descriptor (sin clínicas)': dict(con_descriptor=True, con_cuello=True, con_clinico=False),
             'cuello + clínicas': dict(con_descriptor=False, con_cuello=True, con_clinico=True),
             'vector completo': dict(con_descriptor=True, con_cuello=True, con_clinico=True)}
filas_ab = []
for nombre, kw in variantes.items():
    log('ablación:', nombre)
    comp = componentes_vector(DESC, CUELLO, **kw)
    mejores, _ = ajustar_hiperparametros(comp, clfs=[CLF])
    params = mejores[CLF][0]
    met, _ = evaluar_candidatos({nombre: (comp, ['scaler'])}, clfs=[CLF], rep=None, params={nombre: {CLF: params}})
    b, modelo = entrenar_final(comp, CLF, params)
    p = modelo.predict_proba(b.transform(te))[:, 1]
    a, lo, hi = auc_ic(p)
    mm = metricas(y[te], (p >= 0.5).astype(int), p)
    r = resumen_cv(met, ['Candidato']).iloc[0]
    filas_ab.append({'variante': nombre, 'params': str(params), 'AUC_cv': r['AUC-ROC_mean'], 'MCC_cv': r['MCC_mean'],
                     'Especificidad_cv': r['Especificidad_mean'], 'AUC_prueba': a, 'AUC_ic_inf': lo, 'AUC_ic_sup': hi,
                     'MCC_prueba': mm['MCC'], 'Especificidad_prueba': mm['Especificidad'],
                     'Sensibilidad_prueba': mm['Sensibilidad']})
pd.DataFrame(filas_ab).to_csv(out / 'ablacion_grupos.csv', index=False)
print(pd.DataFrame(filas_ab).to_string(index=False))

# %% 4. ¿el cuello de botella codifica la edad? (solo sanos, folds por sujeto)
tr = filas_entrenamiento()
sanos = tr[(y[tr] == 0) & ~ind['aumentada'].values[tr]]
Xb, ed, g = bloque_cuello(CUELLO)[sanos], edad[sanos, 0], ind['sujeto'].values[sanos]
pred = np.zeros_like(ed)
for a_, b_ in GroupKFold(n_splits=C.K_FOLDS).split(Xb, ed, g):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xb[a_], ed[a_])
    pred[b_] = m.predict(Xb[b_])
media = np.zeros_like(ed)
for a_, b_ in GroupKFold(n_splits=C.K_FOLDS).split(Xb, ed, g):
    media[b_] = ed[a_].mean()
ridge = {'n_imagenes': int(len(ed)), 'n_sujetos_sanos': int(len(set(g))), 'R2': float(r2_score(ed, pred)),
         'MAE': float(mean_absolute_error(ed, pred)), 'MAE_predecir_media': float(mean_absolute_error(ed, media)),
         'edad_media': float(ed.mean()), 'edad_std': float(ed.std())}
guardar_json(ridge, out / 'ridge_edad_desde_cuello.json')
log('Ridge edad <- cuello de botella (sanos):', ridge)

# %% 5. subconjunto de 38 años o más (exploratorio)
edad_suj = pd.Series(edad[:, 0], index=ind['sujeto'].values).groupby(level=0).first()
mayores = set(edad_suj[edad_suj >= C.EDAD_MINIMA_SUBCONJUNTO].index)
mask = np.isin(suj_te, list(mayores))
sub = {'edad_minima': C.EDAD_MINIMA_SUBCONJUNTO,
       'sujetos_prueba': {'EP': int(sum(y_suj[s] == 1 for s in set(suj_te[mask]))),
                          'sanos': int(sum(y_suj[s] == 0 for s in set(suj_te[mask])))},
       'sujetos_entrenamiento': {'EP': int(sum(y_suj[s] == 1 for s in mayores) - sum(y_suj[s] == 1 for s in set(suj_te[mask]))),
                                 'sanos': int(sum(y_suj[s] == 0 for s in mayores) - sum(y_suj[s] == 0 for s in set(suj_te[mask])))}}
if len(set(y[te][mask])) == 2:
    sub['AUC_sistema_prueba'] = float(roc_auc_score(y[te][mask], p_sis[mask]))
    sub['AUC_solo_edad_LDA_prueba'] = float(roc_auc_score(y[te][mask], probs_piso[('solo edad', 'LDA')][mask]))
oof = pd.read_parquet(C.DIR_RES / '04_vectores' / 'cv_predicciones_fuera_de_fold.parquet')
o = oof[(oof.Vector == V) & (oof.Clasificador == CLF) & oof['sujeto'].isin(mayores)]
if o['y'].nunique() == 2:
    sub['AUC_sistema_cv_fuera_de_fold'] = float(roc_auc_score(o['y'], o['prob']))
guardar_json(sub, out / 'subconjunto_38_o_mas.json')
log('subconjunto >= 38 años:', sub)
