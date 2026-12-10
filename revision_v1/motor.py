"""Motor de evaluación por particiones: construye las características dentro de cada partición
(`comun.Bloques`), entrena cada clasificador con originales y aumentadas, y valida con originales."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config as C
from comun import (Bloques, ajustar_y_predecir, clasificador, combinaciones, indice, log, metricas,
                   particiones, spw_entrenamiento, y_todas)


def _es_pesado(componentes):
    return any(c.get('nombre') == 'HOG 4x4' for c in componentes)


def _tarea_particion(nombre, componentes, pasos, clfs, params, r, f, ent, val, guardar_pred):
    y = y_todas()
    b = Bloques(componentes).fit(ent)
    Xtr, Xval = b.transform(ent), b.transform(val)
    spw = spw_entrenamiento()
    filas, preds = [], []
    for c in clfs:
        prob = ajustar_y_predecir(pasos, clasificador(c, (params or {}).get(c), spw), Xtr, y[ent], Xval)
        m = metricas(y[val], (prob >= C.UMBRAL_DEFECTO).astype(int), prob)
        filas.append({'Candidato': nombre, 'Clasificador': c, 'rep': r, 'fold': f, **m})
        if guardar_pred:
            preds.append(pd.DataFrame({'Candidato': nombre, 'Clasificador': c, 'rep': r, 'fold': f,
                                       'fila': val, 'prob': prob}))
    return filas, preds


def evaluar_candidatos(candidatos: dict, clfs=None, rep=0, params=None, guardar_pred=False, n_jobs=None):
    """candidatos: {nombre: (componentes, pasos)}. params: {nombre: {clf: dict}} (hiperparámetros).
    Devuelve (metricas_por_particion, predicciones_fuera_de_fold)."""
    clfs = clfs or C.CLASIFICADORES
    parts = particiones(rep)
    n_jobs = n_jobs or C.N_JOBS
    tareas_ligeras, tareas_pesadas = [], []
    for nombre, (comp, pasos) in candidatos.items():
        for (r, f, ent, val) in parts:
            t = delayed(_tarea_particion)(nombre, comp, pasos, clfs, (params or {}).get(nombre), r, f, ent, val,
                                          guardar_pred)
            (tareas_pesadas if _es_pesado(comp) else tareas_ligeras).append(t)
    log(f'{len(tareas_ligeras)} tareas en paralelo ({n_jobs} procesos) y {len(tareas_pesadas)} pesadas en serie')
    res = Parallel(n_jobs=n_jobs, verbose=5)(tareas_ligeras) if tareas_ligeras else []
    res += [t[0](*t[1], **t[2]) for t in tareas_pesadas]
    filas = [x for r in res for x in r[0]]
    preds = [x for r in res for x in r[1]]
    return pd.DataFrame(filas), (pd.concat(preds, ignore_index=True) if preds else None)


# ------------------------------------------------------------------------------- ajuste de hiperparámetros
def _evaluar_combo(c, params, mats, spw):
    """MCC medio de una combinación de hiperparámetros sobre los folds precalculados.
    Si la combinación no puede ajustarse en algún fold (p. ej. QDA sin regularización con covarianza
    singular), se marca como no ajustable (NaN) y queda fuera de la selección."""
    vals = []
    for Xtr, ytr, Xval, yval in mats:
        try:
            prob = ajustar_y_predecir(['scaler'], clasificador(c, params, spw), Xtr, ytr, Xval)
        except np.linalg.LinAlgError:
            return float('nan')
        vals.append(metricas(yval, (prob >= C.UMBRAL_DEFECTO).astype(int), prob)[C.CRITERIO_AJUSTE])
    return float(np.mean(vals))


def ajustar_hiperparametros(componentes, clfs=None, n_jobs=None):
    """Búsqueda en malla con los 5 folds base (rep 0), validando con originales y criterio MCC.
    Devuelve {clf: (mejores_params, mcc_medio)} y la tabla completa de la malla."""
    clfs = clfs or C.CLASIFICADORES
    y = y_todas()
    spw = spw_entrenamiento()
    mats = []
    for (_, _, ent, val) in particiones(0):
        b = Bloques(componentes).fit(ent)
        mats.append((b.transform(ent), y[ent], b.transform(val), y[val]))
    tareas = [(c, p) for c in clfs for p in combinaciones(C.MALLAS[c])]
    vals = Parallel(n_jobs=n_jobs or C.N_JOBS)(delayed(_evaluar_combo)(c, p, mats, spw) for c, p in tareas)
    tabla = pd.DataFrame([{'Clasificador': c, 'params': p, C.CRITERIO_AJUSTE: v} for (c, p), v in zip(tareas, vals)])
    tabla['ajustable'] = tabla[C.CRITERIO_AJUSTE].notna()
    for _, f in tabla[~tabla.ajustable].iterrows():
        log(f'  no ajustable: {f.Clasificador} {f.params}')
    mejores = {}
    for c in clfs:
        sub = tabla[tabla.Clasificador == c]
        # desempate: primera combinación de la malla (orden de la malla) entre las de mayor MCC
        i = sub[C.CRITERIO_AJUSTE].idxmax()
        mejores[c] = (sub.loc[i, 'params'], float(sub.loc[i, C.CRITERIO_AJUSTE]))
    return mejores, tabla


# ------------------------------------------------------------------------------- modelo final
def entrenar_final(componentes, clf_nombre, params, filas_ent=None):
    """Ajusta Bloques y Pipeline(scaler, clf) con todo el entrenamiento. Devuelve (bloques, modelo)."""
    from comun import filas_entrenamiento, pipeline
    ent = filas_entrenamiento() if filas_ent is None else filas_ent
    b = Bloques(componentes).fit(ent)
    X = b.transform(ent)
    modelo = pipeline(['scaler'], clasificador(clf_nombre, params, spw_entrenamiento()), X.shape[1])
    modelo.fit(X, y_todas()[ent])
    return b, modelo
