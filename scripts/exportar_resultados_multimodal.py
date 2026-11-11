#!/usr/bin/env python
"""
Exporta resultados CRUDOS de la evaluacion de los vectores multimodales, para que las
pruebas estadisticas lean archivos y no salidas impresas de notebooks.

Que hace (no repite el fine tuning: usa los hiperparametros ya guardados):
  1. Para cada uno de los 12 vectores (vectores_multimodales/vector_*.npz) y los 4
     clasificadores (RF, LDA, QDA, XGB), en dos configuraciones:
        - sin_tuning : configuracion inicial (la de evaluacion_clasificadores_multimodal.ipynb)
        - con_tuning : mejores hiperparametros de resultados/03_clasificacion/fine_tuning_resultados.csv
     calcula las 6 metricas POR FOLD con la misma validacion cruzada del proyecto
     (StratifiedGroupKFold, K=5, por sujeto, semilla 42, entrenamiento con originales +
     aumentadas).
  2. La validacion de cada fold se calcula de DOS maneras, columna `Validacion`:
        - originales : solo imagenes originales (lo que hacia la CV sin fine tuning)
        - todas      : originales + aumentadas (lo que hacia la CV con fine tuning)
  3. Ajusta cada modelo con TODO el entrenamiento y guarda la prediccion por imagen del
     conjunto de prueba (y_true, probabilidad, y_pred con umbral 0,5).
  4. Compara con los CSV originales para decir si esta corrida reproduce las tablas.

Salidas en --out-dir (por defecto resultados/03_clasificacion/exportados/):
  cv_por_fold.csv, prediccion_test.csv, folds_sujetos.csv, best_params_usados.csv,
  verificacion_reproduccion.csv, manifest.json
Los resultados parciales de cada vector se guardan en _parciales/ y se reutilizan si el
script se interrumpe (usa --rehacer para ignorarlos).

Uso (con el .venv activado; las rutas por defecto se resuelven desde la raiz del repositorio):
    python scripts/exportar_resultados_multimodal.py
"""
import argparse
import ast
import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent          # raiz del repositorio (este archivo esta en scripts/)
K_FOLDS = 5
SEED = 42
METRIC_KEYS = ['AUC-ROC', 'Balanced Accuracy', 'F1', 'Sensibilidad', 'Especificidad', 'MCC']
CLASIFICADORES = ['RF', 'LDA', 'QDA', 'XGB']
CONFIGURACIONES = ['sin_tuning', 'con_tuning']
REQUIRED_KEYS = ['X', 'label', 'split', 'subject', 'is_augmented']


# ── Mismos clasificadores y metricas que evaluacion_clasificadores_multimodal.ipynb ──
def make_classifiers(scale_pos_weight=1.0):
    return {
        'RF': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=100, max_depth=8, min_samples_leaf=4, min_samples_split=5,
                max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)),
        ]),
        'LDA': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LinearDiscriminantAnalysis(solver='svd', tol=1e-4)),
        ]),
        'QDA': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', QuadraticDiscriminantAnalysis(reg_param=0.1)),
        ]),
        'XGB': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=3, gamma=0.1,
                reg_lambda=1.0, reg_alpha=0.0, scale_pos_weight=scale_pos_weight,
                eval_metric='logloss', random_state=42, n_jobs=-1, verbosity=0)),
        ]),
    }


def compute_metrics(y_true, y_pred, y_proba):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:  # un solo clase en el conjunto
        auc = float('nan')
    return {
        'AUC-ROC': auc,
        'Balanced Accuracy': balanced_accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'Sensibilidad': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        'Especificidad': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        'MCC': matthews_corrcoef(y_true, y_pred),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def tarea_desde_nombre(fname):
    s = str(fname).lower()
    if s.startswith('sp'):
        return 'espiral'
    if s.startswith('mea'):
        return 'meandro'
    return ''


def load_best_params(tuning_csv):
    df = pd.read_csv(tuning_csv)
    out = {}
    for _, r in df.iterrows():
        out[(r['Vector'], r['Clasificador'])] = ast.literal_eval(r['best_params'])
    return out


# ── Procesamiento de un vector ──────────────────────────────────────────────────
def process_vector(vec_name, npz_path, best_params):
    d = np.load(npz_path, allow_pickle=True)
    missing = [k for k in REQUIRED_KEYS if k not in d.files]
    if missing:
        raise KeyError(f'{npz_path.name}: faltan las claves {missing}. Tiene: {d.files}')

    split = d['split'].astype(str)
    X_all, y_all = d['X'].astype(float), d['label'].astype(int)
    subj_all, aug_all = d['subject'].astype(str), d['is_augmented'].astype(bool)
    fname_all = d['filename'].astype(str) if 'filename' in d.files else np.array([''] * len(split))

    tr_m, te_m = split == 'train', split == 'test'
    X, y, g, aug = X_all[tr_m], y_all[tr_m], subj_all[tr_m], aug_all[tr_m]
    X_te, y_te = X_all[te_m], y_all[te_m]
    fn_te, sj_te = fname_all[te_m], subj_all[te_m]

    spw = float((y == 0).sum() / max(int((y == 1).sum()), 1))
    cv = StratifiedGroupKFold(n_splits=min(K_FOLDS, len(np.unique(g))), shuffle=True, random_state=SEED)
    splits = list(cv.split(X, y, groups=g))

    cv_rows, test_rows = [], []
    for config in CONFIGURACIONES:
        pipes = make_classifiers(spw)
        for clf_name in CLASIFICADORES:
            pipe = pipes[clf_name]
            if config == 'con_tuning':
                key = (vec_name, clf_name)
                if key not in best_params:
                    raise KeyError(f'Sin best_params para {key} en fine_tuning_resultados.csv')
                pipe.set_params(**best_params[key])

            for fold, (tr_idx, va_idx) in enumerate(splits, 1):
                est = clone(pipe).fit(X[tr_idx], y[tr_idx])
                pred = est.predict(X[va_idx])
                proba = est.predict_proba(X[va_idx])[:, 1]
                orig = ~aug[va_idx]
                # mismo respaldo que el notebook: si no quedan ambas clases en originales
                if orig.sum() == 0 or len(np.unique(y[va_idx][orig])) < 2:
                    orig = np.ones(len(va_idx), dtype=bool)
                for validacion, mask in (('originales', orig), ('todas', np.ones(len(va_idx), dtype=bool))):
                    m = compute_metrics(y[va_idx][mask], pred[mask], proba[mask])
                    cv_rows.append({'Vector': vec_name, 'Clasificador': clf_name, 'Configuracion': config,
                                    'Validacion': validacion, 'Fold': fold, 'n_val': int(mask.sum()),
                                    'n_pos': int((y[va_idx][mask] == 1).sum()),
                                    'n_sujetos_val': int(len(np.unique(g[va_idx]))), **m})

            # modelo final con todo el entrenamiento -> prediccion por imagen de prueba
            est = clone(pipe).fit(X, y)
            pred_te = est.predict(X_te)
            proba_te = est.predict_proba(X_te)[:, 1]
            for i in range(len(y_te)):
                test_rows.append({'Vector': vec_name, 'Clasificador': clf_name, 'Configuracion': config,
                                  'filename': fn_te[i], 'sujeto': sj_te[i], 'tarea': tarea_desde_nombre(fn_te[i]),
                                  'y_true': int(y_te[i]), 'y_proba': float(proba_te[i]), 'y_pred': int(pred_te[i])})

    folds = [tuple(sorted(set(g[va_idx]))) for _, va_idx in splits]
    info = {'archivo': npz_path.name, 'bytes': npz_path.stat().st_size, 'sha256': sha256(npz_path),
            'claves': list(d.files), 'shape_X': list(d['X'].shape), 'n_train': int(tr_m.sum()),
            'n_test': int(te_m.sum()), 'n_aumentadas_train': int(aug.sum()),
            'sujetos_train': int(len(np.unique(g))), 'sujetos_test': int(len(np.unique(sj_te))),
            'scale_pos_weight': spw}
    return pd.DataFrame(cv_rows), pd.DataFrame(test_rows), folds, info


# ── Verificacion contra los CSV originales de resultados/03_clasificacion ───────
def verificar(df_cv, ref_path, config, validacion, etiqueta):
    if not ref_path.exists():
        return None
    ref = pd.read_csv(ref_path)
    sub = df_cv[(df_cv['Configuracion'] == config) & (df_cv['Validacion'] == validacion)]
    mean = sub.groupby(['Vector', 'Clasificador'])[METRIC_KEYS].mean().reset_index()
    mrg = mean.merge(ref, on=['Vector', 'Clasificador'], suffixes=('_nuevo', '_ref'))
    rows = []
    for m in METRIC_KEYS:
        diff = (mrg[m] - mrg[f'{m}_mean']).abs()
        rows.append({'comparacion': etiqueta, 'metrica': m, 'n_filas': len(mrg),
                     'dif_max': float(diff.max()), 'dif_media': float(diff.mean()),
                     'n_dif_mayor_0.005': int((diff > 0.005).sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vectors-dir', default=str(ROOT / 'vectores_multimodales'))
    ap.add_argument('--tuning-csv', default=str(ROOT / 'resultados' / '03_clasificacion' / 'fine_tuning_resultados.csv'))
    ap.add_argument('--cv-ref-csv', default=str(ROOT / 'resultados' / '03_clasificacion' / 'cv_resultados_completos.csv'),
                    help='CSV original de la CV sin fine tuning, para verificar la reproduccion')
    ap.add_argument('--out-dir', default=str(ROOT / 'resultados' / '03_clasificacion' / 'exportados'))
    ap.add_argument('--solo', nargs='*', default=None, help='nombres de vector (sin .npz) para una prueba parcial')
    ap.add_argument('--rehacer', action='store_true', help='ignorar los resultados parciales ya guardados')
    args = ap.parse_args()

    vectors_dir, out_dir = Path(args.vectors_dir), Path(args.out_dir)
    tuning_csv, cv_ref = Path(args.tuning_csv), Path(args.cv_ref_csv)
    part_dir = out_dir / '_parciales'
    part_dir.mkdir(parents=True, exist_ok=True)

    if not tuning_csv.exists():
        sys.exit(f'No se encontro {tuning_csv}. Hace falta resultados/03_clasificacion/fine_tuning_resultados.csv')
    npzs = sorted(p for p in vectors_dir.glob('vector_*.npz'))
    if args.solo:
        npzs = [p for p in npzs if p.stem in args.solo]
    if not npzs:
        sys.exit(f'No hay vector_*.npz en {vectors_dir}')

    best_params = load_best_params(tuning_csv)
    print(f'{len(npzs)} vectores | sklearn {sklearn.__version__} | xgboost {xgboost.__version__} | '
          f'{datetime.now():%Y-%m-%d %H:%M}')

    cv_parts, test_parts, folds_by_vec, infos = [], [], {}, {}
    t_all = time.time()
    for i, p in enumerate(npzs, 1):
        vec = p.stem
        f_cv, f_te, f_info = part_dir / f'cv_{vec}.csv', part_dir / f'test_{vec}.csv', part_dir / f'info_{vec}.json'
        f_folds = part_dir / f'folds_{vec}.json'
        if not args.rehacer and all(f.exists() for f in (f_cv, f_te, f_info, f_folds)):
            print(f'[{i}/{len(npzs)}] {vec}: reutilizo resultados parciales')
            df_cv, df_te = pd.read_csv(f_cv), pd.read_csv(f_te)
            folds = [tuple(x) for x in json.loads(f_folds.read_text())]
            info = json.loads(f_info.read_text())
        else:
            t0 = time.time()
            print(f'[{i}/{len(npzs)}] {vec} ...', end=' ', flush=True)
            df_cv, df_te, folds, info = process_vector(vec, p, best_params)
            df_cv.to_csv(f_cv, index=False)
            df_te.to_csv(f_te, index=False)
            f_info.write_text(json.dumps(info, indent=1))
            f_folds.write_text(json.dumps([list(x) for x in folds]))
            print(f'{time.time() - t0:.0f} s')
        cv_parts.append(df_cv)
        test_parts.append(df_te)
        folds_by_vec[vec] = folds
        infos[vec] = info

    df_cv, df_te = pd.concat(cv_parts, ignore_index=True), pd.concat(test_parts, ignore_index=True)
    df_cv.to_csv(out_dir / 'cv_por_fold.csv', index=False)
    df_te.to_csv(out_dir / 'prediccion_test.csv', index=False)

    # los folds dependen solo de y y los sujetos: deben ser identicos en todos los vectores
    first = next(iter(folds_by_vec.values()))
    folds_iguales = all(f == first for f in folds_by_vec.values())
    pd.DataFrame([{'Fold': k + 1, 'sujeto': s} for k, fs in enumerate(first) for s in fs]).to_csv(
        out_dir / 'folds_sujetos.csv', index=False)
    pd.DataFrame([{'Vector': v, 'Clasificador': c, 'best_params': str(p)}
                  for (v, c), p in sorted(best_params.items())]).to_csv(out_dir / 'best_params_usados.csv', index=False)

    ver = [verificar(df_cv, cv_ref, 'sin_tuning', 'originales', 'sin_tuning/originales vs cv_resultados_completos.csv'),
           verificar(df_cv, tuning_csv, 'con_tuning', 'todas', 'con_tuning/todas vs fine_tuning_resultados.csv')]
    ver = [v for v in ver if v is not None]
    if ver:
        df_ver = pd.concat(ver, ignore_index=True)
        df_ver.to_csv(out_dir / 'verificacion_reproduccion.csv', index=False)
        print('\nReproduccion respecto a los CSV originales (media por fold):')
        print(df_ver.to_string(index=False, float_format='{:.4f}'.format))

    manifest = {
        'fecha': datetime.now().isoformat(timespec='seconds'), 'duracion_s': round(time.time() - t_all),
        'python': sys.version.split()[0], 'plataforma': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'k_folds': K_FOLDS, 'semilla': SEED,
        'folds_identicos_entre_vectores': folds_iguales,
        'fine_tuning_csv': {'ruta': str(tuning_csv), 'sha256': sha256(tuning_csv), 'filas': len(best_params)},
        'vectores': infos,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')

    print(f'\nFilas cv_por_fold: {len(df_cv)} | prediccion_test: {len(df_te)} | folds identicos: {folds_iguales}')
    print(f'Listo en {time.time() - t_all:.0f} s. Archivos en {out_dir}/')


if __name__ == '__main__':
    main()
