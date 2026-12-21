"""
12 · Ablación: corrección por comparaciones múltiples en prueba y regla con el AUC (post hoc).

Lee las predicciones guardadas por el script 09 (no reentrena nada) y calcula:
  1. Para las cinco diferencias de AUC en prueba (vector completo - variante), el p bootstrap bilateral con los
     mismos 1000 remuestreos por sujeto del script 09 (estratificados por clase, semilla de config):
     p = 2 · min(proporción de diferencias <= 0, proporción >= 0), con corrección de Holm para las cinco.
     Antes comprueba que esos remuestreos reproducen los IC del 95 % de ablacion_diferencias.csv.
  2. Análisis de sensibilidad post hoc, no previsto en la regla: la misma regla de aporte con el Wilcoxon sobre el
     AUC en validación cruzada (en lugar del MCC), para los cinco contrastes. Usa las columnas AUC_cv_* que ya
     calcula el script 09.

Salida: resultados/07_control_edad/ablacion_correccion_prueba.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import config as C  # noqa: E402
from comun import bootstrap_por_sujeto, log  # noqa: E402

out = C.DIR_RES / '07_control_edad'
COMPLETO = 'vector completo'
TOL_CERO = 1e-12   # misma tolerancia que el script 09
# variante sin cada grupo (misma definición que QUITAR_GRUPO del script 09); las variantes «solo ...» quitan dos grupos
GRUPO_QUITADO = {'cuello + descriptor (sin clínicas)': 'clínico', 'cuello + clínicas': 'descriptor',
                 'descriptor + clínicas': 'cuello'}


def holm(p):
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for k, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - k) * p[i]))
        ajust[i] = acumulado
    return ajust


pred = pd.read_csv(out / 'ablacion_predicciones_prueba.csv')
dif = pd.read_csv(out / 'ablacion_diferencias.csv').set_index('variante')
variantes = list(dict.fromkeys(pred.variante))
ref = pred[pred.variante == COMPLETO].reset_index(drop=True)
for v in variantes:
    assert (pred[pred.variante == v].filename.values == ref.filename.values).all(), f'orden distinto en {v}'
y = ref.y.values
sujetos = ref.sujeto.values
idx = {s: np.where(sujetos == s)[0] for s in np.unique(sujetos)}
y_suj = {s: int(y[idx[s][0]]) for s in idx}
prob = {v: pred[pred.variante == v].prob.values for v in variantes}


def auc_todas(muestra):
    ii = np.concatenate([idx[s] for s in muestra])
    return np.array([roc_auc_score(y[ii], prob[v][ii]) for v in variantes])


B = bootstrap_por_sujeto(sujetos, y_suj, auc_todas)
log(f'remuestreos válidos: {len(B)} de {C.N_BOOTSTRAP} (semilla {C.SEMILLA})')

filas = []
for v in dif.index:
    D = B[:, variantes.index(COMPLETO)] - B[:, variantes.index(v)]
    lo, hi = np.percentile(D, [2.5, 97.5])
    assert abs(lo - dif.loc[v, 'ic_inf']) < 1e-9 and abs(hi - dif.loc[v, 'ic_sup']) < 1e-9, \
        f'los remuestreos no reproducen el IC del script 09 en {v}'
    filas.append({'variante': v, 'grupo_quitado': GRUPO_QUITADO.get(v), 'dif_auc_prueba': dif.loc[v, 'dif_auc_prueba'], 'ic_inf': lo, 'ic_sup': hi,
                  'p_bootstrap': min(1.0, 2 * min((D <= 0).mean(), (D >= 0).mean())),
                  'AUC_cv_mediana_dif': dif.loc[v, 'AUC_cv_mediana_dif'],
                  'AUC_cv_n_favor_completo': int(dif.loc[v, 'AUC_cv_n_favor_completo']),
                  'AUC_cv_n_favor_variante': int(dif.loc[v, 'AUC_cv_n_favor_variante']),
                  'AUC_cv_n_empates': int(dif.loc[v, 'AUC_cv_n_empates']),
                  'AUC_cv_p_holm': dif.loc[v, 'AUC_cv_p_holm']})
res = pd.DataFrame(filas)
res['p_bootstrap_holm'] = holm(res['p_bootstrap'])
# con len(B) remuestreos, el menor p distinto de 0 es 2/len(B); un p = 0 se informa como p < 2/len(B)
res['p_bootstrap_resolucion'] = 2 / len(B)
# regla con el AUC en validación cruzada (post hoc, no prevista en la regla): IC del 95 % en prueba que excluye 0,
# mediana de la diferencia de AUC en CV mayor que 0 y Wilcoxon-Holm significativo
aporta = (res.ic_inf > TOL_CERO) & (res.AUC_cv_mediana_dif > 0) & (res.AUC_cv_p_holm < C.ALFA)
# la regla solo se lee en las tres variantes que quitan un grupo; en las «solo ...» queda vacía
res['aporta_post_hoc_auc'] = aporta.where(res.grupo_quitado.notna())
res.to_csv(out / 'ablacion_correccion_prueba.csv', index=False)
print(res.round(4).to_string(index=False))
log('listo: ablacion_correccion_prueba.csv')
