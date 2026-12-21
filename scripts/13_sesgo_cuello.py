"""
13 · Sesgo del cuello de botella en la selección del vector.

La U-Net se entrena con 38 de los 46 sujetos de entrenamiento, fuera de los folds. Este script mide si eso favorece
a los cuellos de botella en la validación cruzada, sin reentrenar ninguna U-Net (usa los cuellos ya extraídos).

  1. Posición media de los 12 vectores agrupados por cuello de botella, en validación cruzada y en prueba
     (resultados/05_pruebas/consistencia_vectores.csv).
  2. Cuello de botella solo, para las cuatro U-Net, con el clasificador seleccionado (LDA), la misma malla y el mismo
     criterio de ajuste que los vectores (MCC medio en los 5 folds de la primera repetición): AUC en validación cruzada
     (media ± DE de las 25 particiones), AUC en prueba con IC por bootstrap por sujeto (1000 remuestreos, semilla de
     config) y la caída entre ambos.
  3. Control: lo mismo con los tres descriptores seleccionados solos, que no dependen de la U-Net.
  4. Regla de lectura, fijada antes de calcular:
     (A) la caída de cada uno de los cuatro cuellos es mayor que la de cada uno de los tres descriptores, y
     (B) la caída es mayor en los cuellos que mejor quedaron en validación cruzada: correlación de Spearman negativa
         entre la posición media en validación cruzada de cada cuello (1 = mejor) y su caída.
     Si se cumplen A y B, el sesgo de la U-Net entrenada fuera de los folds explica el cambio de orden de los vectores;
     si no, se informa que no se cumple.

Controles: el cuello del sistema seleccionado y su descriptor deben reproducir las variantes «solo cuello de botella»
y «solo descriptor» de la ablación del script 09 (diferencia de AUC < 0,002).

Salidas en resultados/10_sesgo_cuello/: posicion_por_cuello.csv, componentes_solos.csv, regla_sesgo.json.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import config as C  # noqa: E402
from comun import (bootstrap_por_sujeto, filas_prueba, guardar_json, indice, log, resumen_cv,  # noqa: E402
                   y_todas)
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos  # noqa: E402
from vectores import componentes_vector, seleccion_sistema  # noqa: E402

out = C.DIR_RES / '10_sesgo_cuello'
out.mkdir(parents=True, exist_ok=True)
ind = indice()
y = y_todas()
sel = seleccion_sistema()
CLF, DESC_SEL, CUELLO_SEL = sel['clasificador'], sel['descriptor'], sel['cuello']
DESCRIPTORES = pd.read_json(C.DIR_RES / '02_descriptores' / 'descriptores_seleccion.json',
                            typ='series')['seleccionados']
CUELLOS = list(C.CUELLOS)
te = filas_prueba()
suj_te = ind['sujeto'].values[te]
y_suj = dict(zip(ind['sujeto'], ind['label']))
idx_te = pd.Series(np.arange(len(te))).groupby(suj_te).indices

# %% 1. posición media por cuello de botella
cons = pd.read_csv(C.DIR_RES / '05_pruebas' / 'consistencia_vectores.csv')
cons['cuello'] = cons['Vector'].str.split(' + ', regex=False).str[0]
assert set(cons['cuello']) == set(CUELLOS), 'los vectores no corresponden a los cuatro cuellos de botella'
pos = (cons.groupby('cuello')[['posicion_cv', 'posicion_prueba']].mean()
       .rename(columns={'posicion_cv': 'posicion_media_cv', 'posicion_prueba': 'posicion_media_prueba'}))
pos['vectores'] = cons.groupby('cuello')['Vector'].count()
pos.reset_index().to_csv(out / 'posicion_por_cuello.csv', index=False)
print(pos.to_string())


# %% 2 y 3. componentes solos
def auc_ic(p):
    yy = y[te]
    base = roc_auc_score(yy, p)
    B = bootstrap_por_sujeto(suj_te, y_suj, lambda m: np.array([roc_auc_score(
        yy[np.concatenate([idx_te[s] for s in m])], p[np.concatenate([idx_te[s] for s in m])])]))
    lo, hi = np.percentile(B[:, 0], [2.5, 97.5])
    return base, lo, hi


def evaluar(nombre, comp):
    log('componente solo:', nombre)
    mejores, _ = ajustar_hiperparametros(comp, clfs=[CLF])
    params = mejores[CLF][0]
    met, _ = evaluar_candidatos({nombre: (comp, ['scaler'])}, clfs=[CLF], rep=None, params={nombre: {CLF: params}},
                                guardar_pred=True)
    r = resumen_cv(met, ['Candidato']).iloc[0]
    b, modelo = entrenar_final(comp, CLF, params)
    p = modelo.predict_proba(b.transform(te))[:, 1]
    a, lo, hi = auc_ic(p)
    return {'params': str(params), 'AUC_cv': r['AUC-ROC_mean'], 'AUC_cv_std': r['AUC-ROC_std'],
            'MCC_cv': r['MCC_mean'], 'AUC_prueba': a, 'AUC_ic_inf': lo, 'AUC_ic_sup': hi, 'caida_auc': r['AUC-ROC_mean'] - a}


filas = []
for k in CUELLOS:
    comp = componentes_vector(DESC_SEL, k, con_descriptor=False, con_cuello=True, con_clinico=False)
    filas.append({'tipo': 'cuello de botella', 'componente': k, **evaluar(k, comp)})
for d in DESCRIPTORES:
    comp = componentes_vector(d, CUELLO_SEL, con_descriptor=True, con_cuello=False, con_clinico=False)
    filas.append({'tipo': 'descriptor', 'componente': d, **evaluar(d, comp)})
res = pd.DataFrame(filas)
res = res.merge(pos[['posicion_media_cv', 'posicion_media_prueba']], left_on='componente', right_index=True, how='left')
res.to_csv(out / 'componentes_solos.csv', index=False)
print(res.drop(columns='params').round(4).to_string(index=False))

# controles frente a la ablación del script 09
ab = pd.read_csv(C.DIR_RES / '07_control_edad' / 'ablacion_grupos.csv').set_index('variante')
for comp, variante in ((CUELLO_SEL, 'solo cuello de botella'), (DESC_SEL, 'solo descriptor')):
    r = res[res.componente == comp].iloc[0]
    for c in ('AUC_cv', 'AUC_prueba'):
        d = abs(r[c] - ab.loc[variante, c])
        log(f'control {comp} frente a «{variante}» ({c}): diferencia {d:.4f}')
        if d > 0.002:
            log(f'AVISO: {comp} no reproduce «{variante}» en {c}')

# %% 4. regla de lectura
cu = res[res.tipo == 'cuello de botella']
de = res[res.tipo == 'descriptor']
A = bool(cu['caida_auc'].min() > de['caida_auc'].max())
rho, p_rho = stats.spearmanr(cu['posicion_media_cv'], cu['caida_auc'])
B = bool(rho < 0)
regla = {'A_caidas_cuellos_mayores_que_descriptores': A,
         'caida_minima_cuellos': float(cu['caida_auc'].min()), 'caida_maxima_descriptores': float(de['caida_auc'].max()),
         'B_spearman_posicion_cv_vs_caida': float(rho), 'B_p': float(p_rho), 'B_cumple': B,
         'sesgo_explica_cambio_de_orden': A and B}
guardar_json(regla, out / 'regla_sesgo.json')
print(regla)
log('listo')
