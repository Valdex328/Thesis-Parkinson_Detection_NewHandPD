# %% [markdown]
# # 08. Umbral, calibración y evaluación final por imagen y por sujeto
# 1. Umbral de Youden con las predicciones fuera de fold de la validación cruzada (las 5
#    repeticiones juntas) del sistema seleccionado. Se fija ANTES de mirar la prueba.
# 2. Calibración: Brier y curva de calibración (fuera de fold y prueba). No se recalibra el modelo.
# 3. Prueba, por imagen: métricas con umbral 0,5 y con el de Youden, con IC del 95 % por bootstrap
#    por sujeto (1000 repeticiones, estratificado) para TODAS las métricas; matrices de confusión;
#    diferencias de AUC entre clasificadores y entre los 3 primeros vectores (pareadas, bootstrap).
# 4. Por sujeto (media de la probabilidad de sus 8 imágenes, y por tarea): matriz 9 + 11,
#    sensibilidad y especificidad con IC exacto de Clopper-Pearson, AUC por sujeto; lo mismo en CV.
# Requiere el script 06. Tiempo: 1 a 3 min.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

import config as C
from comun import bootstrap_por_sujeto, guardar_json, log, metricas
from vectores import seleccion_sistema

d = C.DIR_RES / '04_vectores'
out = C.DIR_RES / '06_evaluacion_final'
out.mkdir(parents=True, exist_ok=True)
sel = seleccion_sistema()
V, CLF = sel['vector'], sel['clasificador']
oof = pd.read_parquet(d / 'cv_predicciones_fuera_de_fold.parquet')
pru = pd.read_csv(d / 'prueba_predicciones.csv')
log('sistema:', V, CLF)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(min(thr[i], 1.0)), float(j[i])


# %% 1. umbral de Youden (fuera de fold, sistema seleccionado)
o = oof[(oof.Vector == V) & (oof.Clasificador == CLF)]
umbral, J = youden(o['y'].values, o['prob'].values)
por_rep = {int(r): youden(g['y'].values, g['prob'].values)[0] for r, g in o.groupby('rep')}
umbrales = {'youden': umbral, 'J': J, 'youden_por_repeticion': por_rep, 'defecto': C.UMBRAL_DEFECTO}
# umbral de Youden de cada clasificador (para la tabla con los 4 modelos)
umbral_clf = {c: youden(g['y'].values, g['prob'].values)[0]
              for c, g in oof[oof.Vector == V].groupby('Clasificador')}
umbrales['youden_por_clasificador'] = umbral_clf
guardar_json(umbrales, out / 'umbral_youden.json')
log('umbral de Youden (fuera de fold):', round(umbral, 4), 'por repetición:', por_rep)

# %% 2. calibración
cal = []
for nombre, df in (('cv_fuera_de_fold', o), ('prueba', pru[(pru.Vector == V) & (pru.Clasificador == CLF)])):
    frac, media = calibration_curve(df['y'], df['prob'], n_bins=10, strategy='quantile')
    cal.append(pd.DataFrame({'conjunto': nombre, 'prob_media': media, 'fraccion_positivos': frac}))
    umbrales[f'brier_{nombre}'] = float(brier_score_loss(df['y'], df['prob']))
pd.concat(cal).to_csv(out / 'calibracion_curva.csv', index=False)
sat = []
oof_v = oof[oof.Vector == V]
for c, g in pru[pru.Vector == V].groupby('Clasificador'):
    p = g['prob'].values
    q = oof_v[oof_v.Clasificador == c]['prob'].values
    sat.append({'Clasificador': c, 'saturadas_prueba_pct': 100 * float(((p < 0.01) | (p > 0.99)).mean()),
                'saturadas_cv_pct': 100 * float(((q < 0.01) | (q > 0.99)).mean()),
                'entre_005_095_cv_pct': 100 * float(((q > 0.05) & (q < 0.95)).mean()),
                'brier_prueba': float(brier_score_loss(g['y'], p)),
                'brier_cv': float(brier_score_loss(oof_v[oof_v.Clasificador == c]['y'], q))})
pd.DataFrame(sat).to_csv(out / 'saturacion_y_brier_por_clasificador.csv', index=False)
guardar_json(umbrales, out / 'umbral_youden.json')

# sensibilidad del umbral: J de Youden fuera de fold en función del umbral (todas las repeticiones y cada una)
filas_j = []
for u in np.round(np.concatenate([[0.01, 0.025], np.arange(0.05, 0.951, 0.05), [0.975, 0.99]]), 3):
    for r, g in [('todas', o)] + [(int(r), g) for r, g in o.groupby('rep')]:
        pr = g['prob'].values >= u
        yy = g['y'].values
        se = (pr & (yy == 1)).sum() / (yy == 1).sum()
        es = (~pr & (yy == 0)).sum() / (yy == 0).sum()
        filas_j.append({'umbral': u, 'repeticion': r, 'Sensibilidad': se, 'Especificidad': es, 'J': se + es - 1})
pd.DataFrame(filas_j).to_csv(out / 'youden_curva_J.csv', index=False)

# %% 3. prueba por imagen con IC por bootstrap por sujeto
y_suj = pru.drop_duplicates('sujeto').set_index('sujeto')['y'].to_dict()


def tabla_metricas(df, umbral_por_clf):
    filas = []
    for c, g in df.groupby('Clasificador'):
        g = g.reset_index(drop=True)
        u = umbral_por_clf(c)
        base = metricas(g['y'].values, (g['prob'].values >= u).astype(int), g['prob'].values)
        idx = g.groupby('sujeto').indices

        def f(muestra):
            filas_b = np.concatenate([idx[s] for s in muestra])
            m = metricas(g['y'].values[filas_b], (g['prob'].values[filas_b] >= u).astype(int), g['prob'].values[filas_b])
            return np.array([m[k] for k in C.METRICAS])
        B = bootstrap_por_sujeto(g['sujeto'].values, y_suj, f)
        fila = {'Clasificador': c, 'umbral': u, **{k: base[k] for k in ['TP', 'FP', 'TN', 'FN']}}
        for j, k in enumerate(C.METRICAS):
            fila[k] = base[k]
            fila[f'{k}_ic_inf'], fila[f'{k}_ic_sup'] = np.percentile(B[:, j], [2.5, 97.5])
        filas.append(fila)
    return pd.DataFrame(filas)


pv = pru[pru.Vector == V]
t05 = tabla_metricas(pv, lambda c: C.UMBRAL_DEFECTO)
tyo = tabla_metricas(pv, lambda c: umbral_clf[c])
t05.to_csv(out / 'prueba_por_imagen_umbral_05.csv', index=False)
tyo.to_csv(out / 'prueba_por_imagen_umbral_youden.csv', index=False)
print(t05[['Clasificador', 'AUC-ROC', 'AUC-ROC_ic_inf', 'AUC-ROC_ic_sup', 'Sensibilidad', 'Especificidad', 'MCC']])

# CV (25 particiones) frente a prueba, vector seleccionado (tabla "nivel_cv_prueba")
met = pd.read_csv(d / 'cv_metricas_por_particion.csv')
cvm = met[met.Vector == V].groupby('Clasificador')[C.METRICAS].mean().add_suffix('_cv')
pd.concat([cvm, t05.set_index('Clasificador')[C.METRICAS].add_suffix('_prueba')], axis=1).reset_index() \
    .to_csv(out / 'cv_frente_a_prueba.csv', index=False)

# diferencias de AUC pareadas (bootstrap por sujeto)


def dif_auc(df_a, df_b):
    a = df_a.set_index('filename')['prob']
    b = df_b.set_index('filename')['prob'].loc[a.index]
    y = df_a.set_index('filename')['y'].loc[a.index].values
    suj = df_a.set_index('filename')['sujeto'].loc[a.index].values
    idx = pd.Series(np.arange(len(a))).groupby(suj).indices
    base = roc_auc_score(y, a.values) - roc_auc_score(y, b.values)

    def f(m):
        ii = np.concatenate([idx[s] for s in m])
        return np.array([roc_auc_score(y[ii], a.values[ii]) - roc_auc_score(y[ii], b.values[ii])])
    B = bootstrap_por_sujeto(suj, y_suj, f)[:, 0]
    lo, hi = np.percentile(B, [2.5, 97.5])
    return base, lo, hi


filas = []
for c in C.CLASIFICADORES:
    if c == CLF:
        continue
    base, lo, hi = dif_auc(pv[pv.Clasificador == CLF], pv[pv.Clasificador == c])
    filas.append({'comparacion': f'{CLF} - {c} ({V})', 'dif_auc': base, 'ic_inf': lo, 'ic_sup': hi,
                  'excluye_0': not (lo <= 0 <= hi)})
for v2 in sel['top3_vectores'][1:]:
    base, lo, hi = dif_auc(pru[(pru.Vector == V) & (pru.Clasificador == CLF)],
                           pru[(pru.Vector == v2) & (pru.Clasificador == CLF)])
    filas.append({'comparacion': f'{V} - {v2} ({CLF})', 'dif_auc': base, 'ic_inf': lo, 'ic_sup': hi,
                  'excluye_0': not (lo <= 0 <= hi)})
pd.DataFrame(filas).to_csv(out / 'prueba_diferencias_auc.csv', index=False)

# curvas ROC (puntos) del vector seleccionado, 4 clasificadores
roc = []
for c, g in pv.groupby('Clasificador'):
    fpr, tpr, thr = roc_curve(g['y'], g['prob'])
    roc.append(pd.DataFrame({'Clasificador': c, 'fpr': fpr, 'tpr': tpr, 'umbral': thr}))
pd.concat(roc).to_csv(out / 'prueba_roc_puntos.csv', index=False)


# %% 4. por sujeto
def clopper_pearson(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def por_sujeto(df, conjunto, umbral_por_clf):
    filas = []
    tareas = {'ambas': df, 'espiral': df[df['filename'].str.lower().str.startswith('sp')],
              'meandro': df[~df['filename'].str.lower().str.startswith('sp')]}
    for t, dt in tareas.items():
        for c, g in dt.groupby('Clasificador'):
            s = g.groupby('sujeto').agg(prob=('prob', 'mean'), y=('y', 'first'), n_imagenes=('prob', 'size'))
            for nombre_u, u in (('0,5', C.UMBRAL_DEFECTO), ('youden', umbral_por_clf(c))):
                pred = (s['prob'] >= u).astype(int)
                tp = int(((pred == 1) & (s.y == 1)).sum()); fn = int(((pred == 0) & (s.y == 1)).sum())
                tn = int(((pred == 0) & (s.y == 0)).sum()); fp = int(((pred == 1) & (s.y == 0)).sum())
                se, es = clopper_pearson(tp, tp + fn), clopper_pearson(tn, tn + fp)
                filas.append({'conjunto': conjunto, 'tarea': t, 'Clasificador': c, 'umbral': nombre_u,
                              'umbral_valor': u, 'sujetos_EP': tp + fn, 'sujetos_sanos': tn + fp,
                              'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
                              'Sensibilidad': tp / (tp + fn), 'Sens_ic_inf': se[0], 'Sens_ic_sup': se[1],
                              'Especificidad': tn / (tn + fp), 'Esp_ic_inf': es[0], 'Esp_ic_sup': es[1],
                              'AUC_por_sujeto': roc_auc_score(s.y, s.prob)})
    return filas


filas = por_sujeto(pv, 'prueba', lambda c: umbral_clf[c])
o0 = oof[(oof.Vector == V) & (oof.rep == 0)]
filas += por_sujeto(o0, 'cv_folds_base', lambda c: umbral_clf[c])
ps = pd.DataFrame(filas)
ps.to_csv(out / 'por_sujeto.csv', index=False)
print(ps[(ps.tarea == 'ambas') & (ps.Clasificador == CLF)].to_string(index=False))
# probabilidad por sujeto del sistema (para el anexo)
pv[pv.Clasificador == CLF].groupby('sujeto').agg(prob=('prob', 'mean'), y=('y', 'first')) \
    .to_csv(out / 'prueba_probabilidad_por_sujeto_sistema.csv')
log('listo')
