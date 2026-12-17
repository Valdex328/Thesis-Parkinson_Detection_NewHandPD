# %% [markdown]
# # 09. Control de la edad y ablación por grupos
# 1. Piso de referencia: LDA y regresión logística con solo la edad y con las 3 clínicas, en CV
#    (25 particiones) y en prueba con IC por bootstrap por sujeto.
# 2. Diferencia de AUC en prueba (sistema - solo edad), pareada, con IC.
# 3. Edad por partición (entrenamiento / prueba) y clase, y Mann-Whitney de la edad de los sanos
#    entre entrenamiento y prueba.
# 4. Subconjunto de 38 años o más (exploratorio): sujetos que quedan, AUC del sistema y de la edad sola
#    en validación cruzada (por repetición y en el conjunto) y en prueba (con IC por bootstrap por sujeto).
# 5. Sensibilidad a la corrección de los datos clínicos (parte de la edad sola): AUC y MCC de la edad sola
#    con los valores originales de NewHandPD y con los corregidos.
# 6. Ablación por grupos con el clasificador seleccionado, ajustado en cada variante (misma malla y criterio):
#    solo cuello de botella; solo descriptor; cuello + descriptor (sin clínicas); cuello + clínicas;
#    descriptor + clínicas; vector completo. Diferencias pareadas del vector completo frente a cada variante
#    y lectura del aporte de cada grupo con la regla fijada abajo.
# 7. ¿El cuello de botella, el descriptor o el vector sin clínicas codifican la edad? Ridge que predice la
#    edad solo con sujetos sanos de entrenamiento, folds por sujeto: R² y MAE (y MAE de predecir la media).
# 8. Sensibilidad a la corrección de los datos clínicos (parte del sistema): el sistema con sus
#    hiperparámetros fijados, cambiando solo las tres columnas clínicas por las originales.
#
# REGLA DE LECTURA DEL APORTE DE CADA GRUPO (fijada antes de calcular nada):
#   Un grupo aporta al vector completo solo si quitarlo empeora el AUC en prueba, con un IC del 95 % por
#   bootstrap por sujeto (diferencia vector completo - variante sin el grupo) que excluye 0, Y el Wilcoxon
#   pareado bilateral sobre el MCC de las 25 particiones, con corrección de Holm por las 5 comparaciones del
#   vector completo con las demás variantes, es significativo a favor del vector completo.
#   Quitar un grupo corresponde a: clínico -> 'cuello + descriptor (sin clínicas)';
#   descriptor -> 'cuello + clínicas'; cuello -> 'descriptor + clínicas'.
#   El contraste 'cuello + descriptor (sin clínicas)' - 'solo descriptor' se reporta como descriptivo, fuera
#   de la regla y de la familia de Holm.
#
# Requiere el script 06 y `resultados/09_csv_clinicos/correcciones_detalle.csv` (versionado; el script 11 solo se
# repite si cambian los CSV clínicos). Reanudable: cada variante de la ablación se guarda al terminar en
# `_ablacion_parcial/` con una firma de su configuración; si la firma no coincide, se recalcula.
# Tiempo: 30 a 60 min (la ablación reajusta el clasificador).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from comun import (Bloques, bloque_clinico, bloque_cuello, bootstrap_por_sujeto, clasificador, filas_entrenamiento,
                   filas_prueba, guardar_json, indice, leer_json, log, metricas, particiones, pipeline, resumen_cv,
                   spw_entrenamiento, wilcoxon_holm, y_todas)
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos
from vectores import componentes_descriptor, componentes_vector, seleccion_sistema

out = C.DIR_RES / '07_control_edad'
out.mkdir(parents=True, exist_ok=True)
ind = indice()
y = y_todas()
sel = seleccion_sistema()
V, CLF, DESC, CUELLO = sel['vector'], sel['clasificador'], sel['descriptor'], sel['cuello']
pru = pd.read_csv(C.DIR_RES / '04_vectores' / 'prueba_predicciones.csv')
sist = pru[(pru.Vector == V) & (pru.Clasificador == CLF)].set_index('fila')
oof_vectores = pd.read_parquet(C.DIR_RES / '04_vectores' / 'cv_predicciones_fuera_de_fold.parquet')
oof_sist = oof_vectores[(oof_vectores.Vector == V) & (oof_vectores.Clasificador == CLF)]
te = filas_prueba()
tr = filas_entrenamiento()
suj_te = ind['sujeto'].values[te]
y_suj = dict(zip(ind['sujeto'], ind['label']))
idx_te = pd.Series(np.arange(len(te))).groupby(suj_te).indices
clin = bloque_clinico()
COL_EDAD = C.COLUMNAS_CLINICAS.index('AGE')
edad = clin[:, [COL_EDAD]]
EDAD_MIN = C.EDAD_MINIMA_SUBCONJUNTO

# Regla de lectura del aporte de cada grupo (ver encabezado). Se define antes de calcular nada.
QUITAR_GRUPO = {'clínico': 'cuello + descriptor (sin clínicas)',
                'descriptor': 'cuello + clínicas',
                'cuello': 'descriptor + clínicas'}
VARIANTES = {'solo cuello de botella': dict(con_descriptor=False, con_cuello=True, con_clinico=False),
             'solo descriptor': dict(con_descriptor=True, con_cuello=False, con_clinico=False),
             'cuello + descriptor (sin clínicas)': dict(con_descriptor=True, con_cuello=True, con_clinico=False),
             'cuello + clínicas': dict(con_descriptor=False, con_cuello=True, con_clinico=True),
             'descriptor + clínicas': dict(con_descriptor=True, con_cuello=False, con_clinico=True),
             'vector completo': dict(con_descriptor=True, con_cuello=True, con_clinico=True)}
COMPLETO = 'vector completo'
TOL_CERO = 1e-12   # tolerancia con la que un límite de un IC del 95 % cuenta como distinto de 0


def aporta_al_vector(dif_auc_ic_inf, mediana_dif_mcc, p_holm_mcc):
    """Regla de lectura: el IC de la diferencia de AUC en prueba (completo - sin el grupo) excluye 0 (con tolerancia
    `TOL_CERO`) a favor del completo Y el Wilcoxon-Holm sobre el MCC en validación cruzada es significativo a favor
    del completo."""
    return bool(dif_auc_ic_inf > TOL_CERO and mediana_dif_mcc > 0 and p_holm_mcc < C.ALFA)


def ic95(B):
    return np.percentile(B, [2.5, 97.5])


def auc_ic(prob, filas=te):
    yy = y[filas]
    base = roc_auc_score(yy, prob)
    B = bootstrap_por_sujeto(suj_te, y_suj, lambda m: np.array([roc_auc_score(yy[np.concatenate([idx_te[s] for s in m])],
                                                                               prob[np.concatenate([idx_te[s] for s in m])])]))
    lo, hi = ic95(B[:, 0])
    return base, lo, hi


def leer_correcciones():
    """`09_csv_clinicos/correcciones_detalle.csv`, exigiendo que esté completo (se lee al empezar, antes de los análisis)."""
    ruta = C.DIR_RES / '09_csv_clinicos' / 'correcciones_detalle.csv'
    try:
        det = pd.read_csv(ruta)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        det = pd.DataFrame()
    if (not {'tarea', 'IMAGE_NAME', 'variable', 'original', 'corregido'} <= set(det.columns)
            or not {'spiral', 'meander'} <= set(det['tarea'])):
        sys.exit(f'ERROR: {ruta} falta, está vacío o incompleto (se esperan las columnas tarea, IMAGE_NAME, variable, '
                 'original y corregido, y las tareas spiral y meander). Recuperarlo con: '
                 'git checkout -- resultados/09_csv_clinicos')
    return det


CORRECCIONES = leer_correcciones()


# %% 1. piso de referencia (solo edad, 3 clínicas)
modelos_piso = {'LDA': lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
                'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
entradas = {'solo edad': edad, '3 clínicas': clin}
filas_cv, filas_te, probs_piso, oof_edad = [], [], {}, []
for nom_x, X in entradas.items():
    for nom_m, f in modelos_piso.items():
        for (r, k, ent, val) in particiones(None):
            m = f().fit(X[ent], y[ent])
            p = m.predict_proba(X[val])[:, 1]
            filas_cv.append({'entrada': nom_x, 'modelo': nom_m, 'rep': r, 'fold': k,
                             **metricas(y[val], (p >= 0.5).astype(int), p)})
            if nom_x == 'solo edad' and nom_m == 'LDA':
                oof_edad.append(pd.DataFrame({'rep': r, 'fold': k, 'fila': val, 'prob': p}))
        m = f().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        probs_piso[(nom_x, nom_m)] = p
        a, lo, hi = auc_ic(p)
        mm = metricas(y[te], (p >= 0.5).astype(int), p)
        filas_te.append({'entrada': nom_x, 'modelo': nom_m, 'AUC_prueba': a, 'AUC_ic_inf': lo, 'AUC_ic_sup': hi,
                         'MCC_prueba': mm['MCC'], 'Especificidad_prueba': mm['Especificidad'],
                         'Sensibilidad_prueba': mm['Sensibilidad']})
oof_edad = pd.concat(oof_edad, ignore_index=True)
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
    lo, hi = ic95(B)
    filas.append({'comparacion': f'sistema - solo edad ({nom_m})', 'dif_auc': base, 'ic_inf': lo, 'ic_sup': hi,
                  'supera_demostrablemente': bool(lo > TOL_CERO)})
pd.DataFrame(filas).to_csv(out / 'diferencia_auc_sistema_edad.csv', index=False)
print(pd.DataFrame(filas).to_string(index=False))

# %% 3. edad por partición (entrenamiento / prueba) y clase
por_suj = pd.DataFrame({'edad': pd.Series(edad[:, 0], index=ind['sujeto'].values).groupby(level=0).first(),
                        'clase': pd.Series(ind['label'].values, index=ind['sujeto'].values).groupby(level=0).first(),
                        'particion': pd.Series(ind['split'].values, index=ind['sujeto'].values).groupby(level=0).first()})
por_suj['particion'] = por_suj['particion'].map({'train': 'entrenamiento', 'test': 'prueba'})
por_suj['clase'] = por_suj['clase'].map({0: 'sano', 1: 'EP'})
filas_edad = []
for part, sub_p in [*por_suj.groupby('particion'), ('total', por_suj)]:
    for cl, sub in sub_p.groupby('clase'):
        e = sub['edad'].values
        filas_edad.append({'particion': part, 'clase': cl, 'n': len(e), 'media': e.mean(),
                           'DE': e.std(ddof=1) if len(e) > 1 else np.nan, 'minimo': e.min(), 'maximo': e.max(),
                           f'n_menores_de_{EDAD_MIN}': int((e < EDAD_MIN).sum())})
pd.DataFrame(filas_edad).to_csv(out / 'edad_por_particion.csv', index=False)
print(pd.DataFrame(filas_edad).to_string(index=False))
mw = {}
for cl in ('sano', 'EP'):
    a_ = por_suj[(por_suj.clase == cl) & (por_suj.particion == 'entrenamiento')]['edad'].values
    b_ = por_suj[(por_suj.clase == cl) & (por_suj.particion == 'prueba')]['edad'].values
    if len(a_) and len(b_):
        r_ = stats.mannwhitneyu(a_, b_, alternative='two-sided')
        mw[cl] = {'n_entrenamiento': len(a_), 'n_prueba': len(b_), 'U_entrenamiento': float(r_.statistic),
                  'U_prueba': float(len(a_) * len(b_) - r_.statistic), 'p_bilateral': float(r_.pvalue)}
guardar_json(mw, out / 'edad_mann_whitney_entrenamiento_vs_prueba.json')
log('Mann-Whitney de la edad (entrenamiento vs prueba):', mw)

# %% 4. subconjunto de 38 años o más (exploratorio)
edad_suj = por_suj['edad']
mayores = set(edad_suj[edad_suj >= EDAD_MIN].index)
mask = np.isin(suj_te, list(mayores))
sub = {'edad_minima': EDAD_MIN,
       'sujetos_prueba': {'EP': int(sum(y_suj[s] == 1 for s in set(suj_te[mask]))),
                          'sanos': int(sum(y_suj[s] == 0 for s in set(suj_te[mask])))},
       'sujetos_entrenamiento': {'EP': int(sum(y_suj[s] == 1 for s in mayores) - sum(y_suj[s] == 1 for s in set(suj_te[mask]))),
                                 'sanos': int(sum(y_suj[s] == 0 for s in mayores) - sum(y_suj[s] == 0 for s in set(suj_te[mask])))}}
p_edad_te = probs_piso[('solo edad', 'LDA')]
if len(set(y[te][mask])) == 2:
    sub['AUC_sistema_prueba'] = float(roc_auc_score(y[te][mask], p_sis[mask]))
    sub['AUC_solo_edad_LDA_prueba'] = float(roc_auc_score(y[te][mask], p_edad_te[mask]))
    # IC por bootstrap por sujeto dentro del subconjunto
    pos_m = np.where(mask)[0]
    idx_m = pd.Series(np.arange(len(pos_m))).groupby(suj_te[pos_m]).indices
    y_m = y[te][pos_m]
    for nombre, prob in (('sistema', p_sis[pos_m]), ('solo_edad_LDA', p_edad_te[pos_m])):
        B = bootstrap_por_sujeto(suj_te[pos_m], y_suj,
                                 lambda m, prob=prob: np.array([roc_auc_score(y_m[np.concatenate([idx_m[s] for s in m])],
                                                                              prob[np.concatenate([idx_m[s] for s in m])])]))
        sub[f'AUC_{nombre}_prueba_ic95'] = [float(v) for v in ic95(B[:, 0])]
# validación cruzada: sistema (predicciones fuera de fold del script 06) y edad sola (LDA), por repetición y en el conjunto
o_s = oof_sist[oof_sist['sujeto'].isin(mayores)]
o_e = oof_edad.assign(sujeto=ind['sujeto'].values[oof_edad['fila']], y=y[oof_edad['fila']])
o_e = o_e[o_e['sujeto'].isin(mayores)]
if o_s['y'].nunique() == 2:
    sub['AUC_sistema_cv_fuera_de_fold'] = float(roc_auc_score(o_s['y'], o_s['prob']))
    for nombre, o in (('sistema', o_s), ('solo_edad_LDA', o_e)):
        por_rep = [float(roc_auc_score(g['y'], g['prob'])) for _, g in o.groupby('rep')]
        sub[f'AUC_{nombre}_cv_por_repeticion'] = por_rep
        sub[f'AUC_{nombre}_cv_media_repeticiones'] = float(np.mean(por_rep))
        sub[f'AUC_{nombre}_cv_conjunto_repeticiones'] = float(roc_auc_score(o['y'], o['prob']))
guardar_json(sub, out / 'subconjunto_38_o_mas.json')
log('subconjunto >= 38 años:', sub)


# %% 5. sensibilidad a la corrección de los datos clínicos: reconstrucción de los valores originales
def clinico_original():
    """Género, mano y edad ORIGINALES de NewHandPD, reconstruidos a partir de los corregidos del bloque clínico y
    de `09_csv_clinicos/correcciones_detalle.csv`. Codificación: género M=0, F=1; mano R=0, L=1; edad numérica."""
    det = CORRECCIONES
    col = {'GENDER': (C.COLUMNAS_CLINICAS.index('GENDER_ENC'), {'M': 0, 'F': 1}),
           'RIGH/LEFT-HANDED': (C.COLUMNAS_CLINICAS.index('HAND_ENC'), {'R': 0, 'L': 1}),
           'AGE': (COL_EDAD, None)}
    orig = clin.copy()
    base = ind['filename'].str.extract(r'^([A-Za-z]+\d+-[HP]\d+)')[0].values   # imagen original de cada fila
    n_incoherentes = 0
    for r in det.to_dict('records'):
        j, codif = col[r['variable']]
        valor = lambda v: float(v) if codif is None else float(codif[str(v).strip()])  # noqa: E731
        filas_r = np.where(base == re.sub(r'\.[A-Za-z0-9]+$', '', str(r['IMAGE_NAME'])))[0]
        if len(filas_r) == 0:
            log(f'AVISO: no se encontró {r["IMAGE_NAME"]} en el índice')
            continue
        n_incoherentes += int(np.any(clin[filas_r, j] != valor(r['corregido'])))
        orig[filas_r, j] = valor(r['original'])
    if n_incoherentes:
        log(f'AVISO: {n_incoherentes} correcciones cuyo valor corregido no coincide con el bloque clínico')
    return orig


clin_orig = clinico_original()
cambiadas = {c: int((clin_orig[:, j] != clin[:, j]).sum()) for j, c in enumerate(C.COLUMNAS_CLINICAS)}
log('filas del índice con valor original distinto del corregido:', cambiadas)
guardar_json(cambiadas, out / 'sensibilidad_filas_revertidas.json')


def edad_sola(X_edad):
    """AUC y MCC de la edad sola (LDA): media de las 25 particiones y prueba."""
    mod = lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())  # noqa: E731
    v = []
    for (r, k, ent, val) in particiones(None):
        p = mod().fit(X_edad[ent], y[ent]).predict_proba(X_edad[val])[:, 1]
        v.append(metricas(y[val], (p >= 0.5).astype(int), p))
    p = mod().fit(X_edad[tr], y[tr]).predict_proba(X_edad[te])[:, 1]
    mm = metricas(y[te], (p >= 0.5).astype(int), p)
    return {'AUC_cv': float(np.mean([a['AUC-ROC'] for a in v])), 'MCC_cv': float(np.mean([a['MCC'] for a in v])),
            'AUC_prueba': float(mm['AUC-ROC']), 'MCC_prueba': float(mm['MCC'])}


ESCENARIOS = (('corregidos', clin), ('originales', clin_orig))
sens = [{'entrada': 'edad sola (LDA)', 'datos': nombre, **edad_sola(X[:, [COL_EDAD]])} for nombre, X in ESCENARIOS]
pd.DataFrame(sens).to_csv(out / 'sensibilidad_datos_originales.csv', index=False)
print(pd.DataFrame(sens).to_string(index=False))

# %% 6. ablación por grupos (clasificador seleccionado, reajustado en cada variante; reanudable)
previo = out / 'ablacion_grupos.csv'
previo = pd.read_csv(previo) if previo.exists() else None   # resultado anterior, para el control de reproducibilidad
parcial = out / '_ablacion_parcial'
parcial.mkdir(exist_ok=True)


def clave_archivo(nombre):
    return ''.join(c if c.isascii() and c.isalnum() else '_' for c in nombre)


def huella(x):
    """Hash rápido del contenido de un arreglo o de un archivo (Path)."""
    datos = x.read_bytes() if hasattr(x, 'read_bytes') else np.ascontiguousarray(x).tobytes()
    return hashlib.sha256(datos).hexdigest()[:16]


HUELLAS = {'cuello': huella(bloque_cuello(CUELLO)), 'clinico': huella(clin),
           'particiones': huella(C.DIR_RES / '00_particiones' / 'particiones.csv')}


def firma_variante(nombre, kw):
    """Todo lo que, si cambia, vuelve inválido el avance guardado de una variante de la ablación."""
    f = {'variante': nombre, 'componentes': kw, 'vector': V, 'clasificador': CLF, 'descriptor': DESC, 'cuello': CUELLO,
         'malla': C.MALLAS[CLF], 'criterio': C.CRITERIO_AJUSTE, 'repeticiones': C.N_REPETICIONES, 'k_folds': C.K_FOLDS,
         'semilla': C.SEMILLA, 'bovw': [c for c in componentes_descriptor(DESC) if c['tipo'] == 'bovw'],
         'huellas': HUELLAS}
    return json.loads(json.dumps(f, sort_keys=True, default=str))


for nombre, kw in VARIANTES.items():
    cl = clave_archivo(nombre)
    firma = firma_variante(nombre, kw)
    if (parcial / f'{cl}_prueba.csv').exists():
        if (parcial / f'{cl}_params.json').exists() and leer_json(parcial / f'{cl}_params.json').get('firma') == firma:
            log(f'ablación: {nombre}: ya calculada')
            continue
        log(f'ablación: {nombre}: el avance guardado tiene otra configuración o no trae firma; se recalcula')
        (parcial / f'{cl}_prueba.csv').unlink()
    log('ablación:', nombre)
    comp = componentes_vector(DESC, CUELLO, **kw)
    mejores, _ = ajustar_hiperparametros(comp, clfs=[CLF])
    params = mejores[CLF][0]
    met, oof_v = evaluar_candidatos({nombre: (comp, ['scaler'])}, clfs=[CLF], rep=None, params={nombre: {CLF: params}},
                                    guardar_pred=True)
    met.to_csv(parcial / f'{cl}_cv.csv', index=False)
    oof_v.to_parquet(parcial / f'{cl}_oof.parquet', index=False)
    guardar_json({'params': params, 'firma': firma}, parcial / f'{cl}_params.json')
    b, modelo = entrenar_final(comp, CLF, params)
    p = modelo.predict_proba(b.transform(te))[:, 1]
    pd.DataFrame({'fila': te, 'prob': p}).to_csv(parcial / f'{cl}_prueba.csv', index=False)   # marca de variante terminada

met_ab, oof_ab, pru_ab, params_ab = [], [], [], {}
for nombre in VARIANTES:
    cl = clave_archivo(nombre)
    met_ab.append(pd.read_csv(parcial / f'{cl}_cv.csv').assign(variante=nombre))
    oof_ab.append(pd.read_parquet(parcial / f'{cl}_oof.parquet').assign(variante=nombre))
    pru_ab.append(pd.read_csv(parcial / f'{cl}_prueba.csv').assign(variante=nombre))
    params_ab[nombre] = leer_json(parcial / f'{cl}_params.json')['params']
met_ab = pd.concat(met_ab, ignore_index=True).drop(columns='Candidato')
oof_ab = pd.concat(oof_ab, ignore_index=True)
pru_ab = pd.concat(pru_ab, ignore_index=True)

# predicciones y métricas por partición
oof_ab = oof_ab.assign(filename=ind['filename'].values[oof_ab['fila']], sujeto=ind['sujeto'].values[oof_ab['fila']],
                       y=y[oof_ab['fila']])[['variante', 'rep', 'fold', 'fila', 'filename', 'sujeto', 'y', 'prob']]
oof_ab.to_parquet(out / 'ablacion_predicciones_oof.parquet', index=False)
pru_ab = pru_ab.assign(filename=ind['filename'].values[pru_ab['fila']], sujeto=ind['sujeto'].values[pru_ab['fila']],
                       y=y[pru_ab['fila']])[['variante', 'filename', 'sujeto', 'y', 'prob']]
pru_ab.to_csv(out / 'ablacion_predicciones_prueba.csv', index=False)
met_ab = met_ab[['variante'] + [c for c in met_ab.columns if c != 'variante']]
met_ab.to_csv(out / 'ablacion_metricas_por_particion.csv', index=False)

# resumen por variante (mismas columnas que antes)
prob_te = {v: g['prob'].values for v, g in pru_ab.groupby('variante', sort=False)}
filas_ab = []
for nombre in VARIANTES:
    p = prob_te[nombre]
    a, lo, hi = auc_ic(p)
    mm = metricas(y[te], (p >= 0.5).astype(int), p)
    r = resumen_cv(met_ab[met_ab.variante == nombre], ['variante']).iloc[0]
    filas_ab.append({'variante': nombre, 'params': str(params_ab[nombre]), 'AUC_cv': r['AUC-ROC_mean'],
                     'MCC_cv': r['MCC_mean'], 'Especificidad_cv': r['Especificidad_mean'], 'AUC_prueba': a,
                     'AUC_ic_inf': lo, 'AUC_ic_sup': hi, 'MCC_prueba': mm['MCC'],
                     'Especificidad_prueba': mm['Especificidad'], 'Sensibilidad_prueba': mm['Sensibilidad']})
ablacion = pd.DataFrame(filas_ab)
ablacion.to_csv(out / 'ablacion_grupos.csv', index=False)
print(ablacion.to_string(index=False))

# la variante 'vector completo' es el sistema del script 06: debe reproducir sus predicciones en prueba
d_auc = abs(roc_auc_score(y[te], prob_te[COMPLETO]) - roc_auc_score(y[te], p_sis))
if d_auc > 0.002:
    log(f'AVISO: la variante "{COMPLETO}" no reproduce las predicciones en prueba del script 06: diferencia de AUC {d_auc:.4f}')
else:
    log(f'la variante "{COMPLETO}" reproduce el AUC en prueba del script 06 (diferencia {d_auc:.4f})')

# control de reproducibilidad frente a la ablación anterior (5 variantes): aviso si difieren en más de 0,002.
# Solo tiene sentido si `previo` es la ablación anterior: si ya trae las 6 variantes, es la salida de una corrida
# anterior de este mismo script y compararla con el resultado actual no controla nada.
if previo is None:
    log('control de reproducibilidad: no había una ablación anterior con la que comparar')
elif set(VARIANTES) <= set(previo['variante']):
    log(f'control de reproducibilidad: ablacion_grupos.csv ya tenía las {len(VARIANTES)} variantes (corrida anterior de '
        'este script); no se compara consigo mismo')
else:
    comun_v = [v for v in previo['variante'] if v in set(ablacion['variante'])]
    filas_ctrl = []
    for v in comun_v:
        a_p, a_n = previo[previo.variante == v].iloc[0], ablacion[ablacion.variante == v].iloc[0]
        for c in ('AUC_cv', 'MCC_cv', 'AUC_prueba', 'MCC_prueba'):
            d = abs(a_p[c] - a_n[c])
            filas_ctrl.append({'variante': v, 'metrica': c, 'anterior': a_p[c], 'recalculado': a_n[c],
                               'diferencia_abs': d, 'supera_0_002': bool(d > 0.002)})
            if d > 0.002:
                log(f'AVISO reproducibilidad: {v}, {c}: anterior {a_p[c]:.4f} frente a recalculado {a_n[c]:.4f}')
    pd.DataFrame(filas_ctrl).to_csv(out / 'control_reproducibilidad.csv', index=False)
    n_dif = sum(f['supera_0_002'] for f in filas_ctrl)
    log(f'control de reproducibilidad: {len(comun_v)} variantes comparadas, {n_dif} diferencias > 0,002 '
        '(detalle en control_reproducibilidad.csv)')

# %% 6b. diferencias pareadas: vector completo - cada una de las otras 5 variantes
nombres_v = list(VARIANTES)
otras = [v for v in nombres_v if v != COMPLETO]
met_ab['particion'] = met_ab['rep'].astype(str) + '-' + met_ab['fold'].astype(str)


def matriz(metrica):
    """Particiones x variantes (la primera columna es el vector completo)."""
    piv = met_ab.pivot_table(index='particion', columns='variante', values=metrica)
    return piv[[COMPLETO] + [v for v in nombres_v if v != COMPLETO]]


orden_cols = [COMPLETO] + otras
wil = {}
for m in ('MCC', 'AUC-ROC'):
    w = wilcoxon_holm(matriz(m).values, orden_cols, 0).set_index('frente_a')
    wil[m] = w


def auc_todas(m):
    ii = np.concatenate([idx_te[s] for s in m])
    return np.array([roc_auc_score(y[te][ii], prob_te[v][ii]) for v in nombres_v])


B_auc = bootstrap_por_sujeto(suj_te, y_suj, auc_todas)
pos_v = {v: i for i, v in enumerate(nombres_v)}


def dif_prueba(a, b):
    base = roc_auc_score(y[te], prob_te[a]) - roc_auc_score(y[te], prob_te[b])
    lo, hi = ic95(B_auc[:, pos_v[a]] - B_auc[:, pos_v[b]])
    return base, lo, hi


filas_d = []
for v in otras:
    base, lo, hi = dif_prueba(COMPLETO, v)
    fila = {'comparacion': f'{COMPLETO} - {v}', 'variante': v, 'dif_auc_prueba': base, 'ic_inf': lo, 'ic_sup': hi,
            'ic_excluye_cero': bool(lo > TOL_CERO or hi < -TOL_CERO)}
    for m, pref in (('MCC', 'MCC'), ('AUC-ROC', 'AUC')):
        w = wil[m].loc[v]
        fila.update({f'{pref}_cv_mediana_dif': w['mediana_dif'], f'{pref}_cv_n_favor_completo': int(w['mejor_primero']),
                     f'{pref}_cv_n_favor_variante': int(w['mejor_otro']), f'{pref}_cv_n_empates': int(w['empates']),
                     f'{pref}_cv_p': w['p'], f'{pref}_cv_p_holm': w['p_holm'],
                     f'{pref}_cv_significativo': bool(w['significativo'])})
    filas_d.append(fila)
dif = pd.DataFrame(filas_d)
dif.to_csv(out / 'ablacion_diferencias.csv', index=False)
print(dif[['comparacion', 'dif_auc_prueba', 'ic_inf', 'ic_sup', 'MCC_cv_mediana_dif', 'MCC_cv_p_holm',
           'AUC_cv_p_holm']].to_string(index=False))

# %% 6c. aporte de cada grupo según la regla fijada en el encabezado
filas_g = []
for grupo, v in QUITAR_GRUPO.items():
    d = dif[dif.variante == v].iloc[0]
    filas_g.append({'tipo': 'regla', 'grupo': grupo, 'variante_sin_el_grupo': v,
                    'dif_auc_prueba': d['dif_auc_prueba'], 'ic_inf': d['ic_inf'], 'ic_sup': d['ic_sup'],
                    'mcc_cv_mediana_dif': d['MCC_cv_mediana_dif'], 'mcc_cv_n_favor_completo': d['MCC_cv_n_favor_completo'],
                    'mcc_cv_n_favor_variante': d['MCC_cv_n_favor_variante'], 'mcc_cv_n_empates': d['MCC_cv_n_empates'],
                    'mcc_cv_p': d['MCC_cv_p'], 'mcc_cv_p_holm': d['MCC_cv_p_holm'],
                    'aporta': aporta_al_vector(d['ic_inf'], d['MCC_cv_mediana_dif'], d['MCC_cv_p_holm'])})
# contraste descriptivo (fuera de la regla y de la familia de Holm): cuello + descriptor (sin clínicas) - solo descriptor
a_, b_ = 'cuello + descriptor (sin clínicas)', 'solo descriptor'
base, lo, hi = dif_prueba(a_, b_)
fila = {'tipo': 'descriptivo', 'grupo': 'cuello (añadido al descriptor)', 'variante_sin_el_grupo': f'{a_} - {b_}',
        'dif_auc_prueba': base, 'ic_inf': lo, 'ic_sup': hi}
w = wilcoxon_holm(matriz('MCC')[[a_, b_]].values, [a_, b_], 0).iloc[0]
fila.update({'mcc_cv_mediana_dif': w['mediana_dif'], 'mcc_cv_n_favor_completo': int(w['mejor_primero']),
             'mcc_cv_n_favor_variante': int(w['mejor_otro']), 'mcc_cv_n_empates': int(w['empates']),
             'mcc_cv_p': w['p'], 'mcc_cv_p_holm': np.nan, 'aporta': np.nan})
filas_g.append(fila)
aporte = pd.DataFrame(filas_g)
aporte.to_csv(out / 'ablacion_aporte_grupos.csv', index=False)
print(aporte.to_string(index=False))

# %% 7. ¿codifican la edad? Ridge solo con sanos de entrenamiento, folds por sujeto
sanos = tr[(y[tr] == 0) & ~ind['aumentada'].values[tr]]
ed, g = edad[sanos, 0], ind['sujeto'].values[sanos]
folds = list(GroupKFold(n_splits=C.K_FOLDS).split(sanos, ed, g))
media = np.zeros_like(ed)
for a_, b_ in folds:
    media[b_] = ed[a_].mean()
mae_media = float(mean_absolute_error(ed, media))


def ridge_edad(extraer):
    """`extraer(filas_fit)` devuelve una función filas -> matriz; todo lo que se ajusta se ajusta dentro del fold."""
    pred = np.zeros_like(ed)
    for a_, b_ in folds:
        tf = extraer(sanos[a_])
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(tf(sanos[a_]), ed[a_])
        pred[b_] = m.predict(tf(sanos[b_]))
    return pred


def con_bloques(**kw):
    """PCA (hasta 200 componentes, limitados por las muestras del fold) y vocabulario ajustados dentro del fold."""
    def extraer(filas_fit):
        return Bloques(componentes_vector(DESC, CUELLO, **kw)).fit(filas_fit).transform
    return extraer


Xcuello = bloque_cuello(CUELLO)
entradas_ridge = {'cuello de botella': lambda filas_fit: (lambda f: Xcuello[f]),
                  f'descriptor ({DESC})': con_bloques(con_descriptor=True, con_cuello=False, con_clinico=False),
                  'vector completo sin clínicas': con_bloques(con_descriptor=True, con_cuello=True, con_clinico=False)}
filas_r = []
for nombre, extraer in entradas_ridge.items():
    log('Ridge de la edad desde:', nombre)
    pred = ridge_edad(extraer)
    filas_r.append({'entrada': nombre, 'R2': float(r2_score(ed, pred)), 'MAE': float(mean_absolute_error(ed, pred)),
                    'MAE_predecir_media': mae_media, 'n_imagenes': int(len(ed)), 'n_sujetos_sanos': int(len(set(g)))})
pd.DataFrame(filas_r).to_csv(out / 'ridge_edad.csv', index=False)
print(pd.DataFrame(filas_r).to_string(index=False))
ridge = {'n_imagenes': int(len(ed)), 'n_sujetos_sanos': int(len(set(g))), 'R2': filas_r[0]['R2'],
         'MAE': filas_r[0]['MAE'], 'MAE_predecir_media': mae_media,
         'edad_media': float(ed.mean()), 'edad_std': float(ed.std())}
guardar_json(ridge, out / 'ridge_edad_desde_cuello.json')
log('Ridge edad <- cuello de botella (sanos):', ridge)

# %% 8. sensibilidad a la corrección: el sistema con las 3 columnas clínicas originales
comp_sis = componentes_vector(DESC, CUELLO)
spw = spw_entrenamiento()


def ajustar_pred(Xa, ya, Xb):
    p = pipeline(['scaler'], clasificador(CLF, sel['params'], spw), Xa.shape[1])
    return p.fit(Xa, ya).predict_proba(Xb)[:, 1]


met_sis = {nombre: [] for nombre, _ in ESCENARIOS}
for (r, k, ent, val) in particiones(None):
    b = Bloques(comp_sis).fit(ent)
    Xa, Xb = b.transform(ent), b.transform(val)
    sl = b.grupos()['clinico']
    for nombre, cl_ in ESCENARIOS:
        Xa2, Xb2 = Xa.copy(), Xb.copy()
        Xa2[:, sl], Xb2[:, sl] = cl_[ent], cl_[val]
        p = ajustar_pred(Xa2, y[ent], Xb2)
        met_sis[nombre].append(metricas(y[val], (p >= 0.5).astype(int), p))
b = Bloques(comp_sis).fit(tr)
Xa, Xb = b.transform(tr), b.transform(te)
sl = b.grupos()['clinico']
filas_s = []
for nombre, cl_ in ESCENARIOS:
    Xa2, Xb2 = Xa.copy(), Xb.copy()
    Xa2[:, sl], Xb2[:, sl] = cl_[tr], cl_[te]
    p = ajustar_pred(Xa2, y[tr], Xb2)
    mm = metricas(y[te], (p >= 0.5).astype(int), p)
    filas_s.append({'entrada': f'sistema ({V}, {CLF})', 'datos': nombre,
                    'AUC_cv': float(np.mean([a['AUC-ROC'] for a in met_sis[nombre]])),
                    'MCC_cv': float(np.mean([a['MCC'] for a in met_sis[nombre]])),
                    'AUC_prueba': float(mm['AUC-ROC']), 'MCC_prueba': float(mm['MCC'])})
sens = pd.concat([pd.DataFrame(sens), pd.DataFrame(filas_s)], ignore_index=True)
sens.to_csv(out / 'sensibilidad_datos_originales.csv', index=False)
print(sens.to_string(index=False))
# comprobación: con los datos corregidos el sistema debe reproducir el resultado del script 06
res06 = pd.read_csv(C.DIR_RES / '04_vectores' / 'cv_resumen_25_particiones.csv')
res06 = res06[(res06.Vector == V) & (res06.Clasificador == CLF)].iloc[0]
for c06, c in (('AUC-ROC_mean', 'AUC_cv'), ('MCC_mean', 'MCC_cv')):
    d = abs(res06[c06] - filas_s[0][c])
    if d > 0.002:
        log(f'AVISO: el sistema con datos corregidos difiere del script 06 en {c}: {filas_s[0][c]:.4f} frente a {res06[c06]:.4f}')
log('listo')
