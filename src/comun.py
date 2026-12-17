"""Funciones comunes del pipeline.

Principios:
- Toda transformación que se ajusta con datos (vocabulario BoVW, PCA, escalador) se ajusta SOLO con
  el entrenamiento de cada partición. La clase `Bloques` hace esto y el escalador y la
  PCA de cada candidato van dentro de un Pipeline.
- En cada fold se entrena con originales y aumentadas de los sujetos de entrenamiento y se valida SOLO
  con las imágenes originales de los sujetos de validación.
- Las filas se identifican por su posición en el índice maestro (`indice()`): 4208 imágenes
  (4048 de entrenamiento, originales y aumentadas, y 160 de prueba).
"""
from __future__ import annotations

import json
import re
import time
from itertools import combinations, product
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score,
                             confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, normalize
from xgboost import XGBClassifier

import config as C

# =============================================================================== utilidades


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def guardar_json(obj, ruta):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def leer_json(ruta):
    with open(ruta, encoding='utf-8') as f:
        return json.load(f)


def id_sujeto(nombres) -> np.ndarray:
    """'sp1-H1.jpg' -> 'H1'; 'mea3-P12_rot_p15.jpg' -> 'P12'."""
    return np.array([re.search(r'-([HP]\d+)', str(n)).group(1) for n in nombres])


def es_aumentada(nombres) -> np.ndarray:
    return ~pd.Series(nombres).astype(str).str.match(r'^[A-Za-z]+\d+-[HP]\d+\.[A-Za-z0-9]+$').values


def tarea(nombres) -> np.ndarray:
    return np.where(pd.Series(nombres).astype(str).str.lower().str.startswith('sp'), 'spiral', 'meander')


def leer_tabla(nombre_base: str, columnas=None) -> pd.DataFrame:
    """Lee <DIR_DESCRIPTORES>/<nombre_base>.parquet (o .csv)."""
    pq = C.DIR_DESCRIPTORES / f'{nombre_base}.parquet'
    if pq.exists():
        return pd.read_parquet(pq, columns=columnas)
    return pd.read_csv(C.DIR_DESCRIPTORES / f'{nombre_base}.csv', usecols=columnas)


# =============================================================================== índice maestro
COLS_META = ['filename', 'label', 'group', 'task', 'split', 'is_augmented', 'aug_type']
_CACHE = {}


def indice() -> pd.DataFrame:
    """Una fila por imagen, en el orden de las tablas de descriptores existentes."""
    if 'indice' in _CACHE:
        return _CACHE['indice']
    ruta = C.DIR_DATOS / 'indice.parquet'
    if ruta.exists():
        df = pd.read_parquet(ruta)
    else:
        meta = leer_tabla(C.DESCRIPTORES_FIJOS['Sobel-Hist Global'], columnas=COLS_META)
        df = pd.DataFrame({
            'filename': meta['filename'].astype(str).values,
            'label': meta['label'].astype(int).values,
            'split': meta['split'].astype(str).values,
            'aumentada': meta['is_augmented'].astype(bool).values,
        })
        df['sujeto'] = id_sujeto(df['filename'])
        df['tarea'] = tarea(df['filename'])
        assert df['filename'].is_unique, 'Hay nombres de archivo repetidos en el índice'
        assert not df.loc[df.split == 'test', 'aumentada'].any(), 'El conjunto de prueba tiene aumentadas'
        df.to_parquet(ruta, index=False)
    _CACHE['indice'] = df
    return df


def y_todas() -> np.ndarray:
    return indice()['label'].values


def filas_entrenamiento() -> np.ndarray:
    return np.where(indice()['split'].values == 'train')[0]


def filas_prueba() -> np.ndarray:
    return np.where(indice()['split'].values == 'test')[0]


def spw_entrenamiento() -> float:
    y = y_todas()[filas_entrenamiento()]
    return float((y == 0).sum() / max(int((y == 1).sum()), 1))


# =============================================================================== particiones
def particiones_df() -> pd.DataFrame:
    return pd.read_csv(C.DIR_RES / '00_particiones' / 'particiones.csv')


def particiones(rep: int | None = None):
    """Lista de (rep, fold, filas_entrenamiento, filas_validacion_originales).

    rep=None -> todas las repeticiones; rep=0 -> folds base (los de `folds_base.csv`)."""
    p = particiones_df()
    ind = indice()
    tr = ind['split'].values == 'train'
    reps = range(C.N_REPETICIONES) if rep is None else [rep]
    salida = []
    for r in reps:
        mapa = dict(zip(p['sujeto'], p[f'fold_r{r}']))
        fold_fila = ind['sujeto'].map(mapa).values
        for f in range(1, C.K_FOLDS + 1):
            val = np.where(tr & (fold_fila == f) & ~ind['aumentada'].values)[0]
            ent = np.where(tr & (fold_fila != f))[0]
            assert len(set(ind['sujeto'].values[val]) & set(ind['sujeto'].values[ent])) == 0
            salida.append((r, f, ent, val))
    return salida


# =============================================================================== preprocesamiento (copia de 01)
import cv2  # noqa: E402


def preprocesar(ruta: Path) -> np.ndarray:
    """Gris uint8 224x224 con CLAHE y mediana 3x3 (idéntico a preprocess_image de 01)."""
    img = cv2.imread(str(ruta))
    img = cv2.resize(img, (C.TARGET_SIZE[1], C.TARGET_SIZE[0]), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_TILE).apply(img)
    return cv2.medianBlur(img, C.MEDIANA_PREPROC)


def _rotar(img, ang):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _brillo(img, f):
    inv = np.clip((255 - img.astype(np.float32)) * f, 0, 255)
    return (255 - inv).astype(np.uint8)


def aumentar(img: np.ndarray, stem: str):
    """Mismas 10 variantes y nombres que augment_image de 01."""
    out = []
    for a in C.AUG_ROTACIONES:
        tag = f'rot_p{a}' if a > 0 else f'rot_m{abs(a)}'
        out.append((f'{stem}_{tag}.jpg', _rotar(img, a)))
    out.append((f'{stem}_flipH.jpg', cv2.flip(img, 1)))
    out.append((f'{stem}_flipV.jpg', cv2.flip(img, 0)))
    out.append((f'{stem}_bright_up.jpg', _brillo(img, C.AUG_BRILLO[0])))
    out.append((f'{stem}_bright_dn.jpg', _brillo(img, C.AUG_BRILLO[1])))
    for k in C.AUG_MEDIANAS:
        out.append((f'{stem}_med{k}.jpg', cv2.medianBlur(img, k)))
    return out


def imagenes_preprocesadas():
    """Genera (filename, imagen gris uint8) para las 4208 imágenes del índice (originales de
    entrenamiento y prueba, y las 10 aumentadas de cada original de entrenamiento)."""
    ind = indice()
    split = dict(zip(ind['filename'], ind['split']))
    for carpeta in C.ESTRUCTURA_DATASET:
        d = C.RAIZ / carpeta
        for ruta in sorted(p for p in d.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}):
            img = preprocesar(ruta)
            yield ruta.name, img
            if split.get(ruta.name) == 'train':
                for nombre, im in aumentar(img, ruta.stem):
                    yield nombre, im


# =============================================================================== bloques de características
def bloque_fijo(nombre: str) -> np.ndarray:
    """Descriptor fijo (HOG o Sobel) alineado al índice. Se guarda como .npy para leerlo con mmap."""
    ruta = C.DIR_DATOS / 'bloques' / f'{C.DESCRIPTORES_FIJOS[nombre]}.npy'
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        log(f'convirtiendo {nombre} a .npy (una sola vez)')
        df = leer_tabla(C.DESCRIPTORES_FIJOS[nombre])
        orden = pd.Series(np.arange(len(df)), index=df['filename'].astype(str).values)
        pos = orden.loc[indice()['filename'].values].values
        cols = [c for c in df.columns if c not in COLS_META]
        np.save(ruta, df[cols].values.astype(np.float32)[pos])
        del df
    return np.load(ruta, mmap_mode='r')


def bloque_cuello(clave: str) -> np.ndarray:
    """Cuello de botella (256) de la U-Net reentrenada, alineado al índice por nombre de archivo."""
    k = f'cuello_{clave}'
    if k in _CACHE:
        return _CACHE[k]
    d = np.load(C.CUELLOS[clave], allow_pickle=True)
    nombres = np.concatenate([d['train_filenames'], d['test_filenames']]).astype(str)
    X = np.concatenate([d['train_features'], d['test_features']]).astype(np.float32)
    lab = np.concatenate([d['train_labels'], d['test_labels']]).astype(int)
    orden = pd.Series(np.arange(len(nombres)), index=nombres)
    ind = indice()
    pos = orden.loc[ind['filename'].values].values
    assert (lab[pos] == ind['label'].values).all(), f'Etiquetas desalineadas en el cuello {clave}'
    _CACHE[k] = X[pos]
    return _CACHE[k]


def bloque_clinico() -> np.ndarray:
    if 'clinico' in _CACHE:
        return _CACHE['clinico']
    marcos = []
    for t in ('spiral', 'meander'):
        df = pd.read_csv(C.DIR_CLINICOS / f'clinical_features_{t}.csv')
        df['tarea'] = t
        marcos.append(df.rename(columns={'_ID_EXAM': 'sujeto'}))
    cl = pd.concat(marcos).drop_duplicates(['sujeto', 'tarea']).set_index(['sujeto', 'tarea'])
    ind = indice()
    X = cl.loc[list(zip(ind['sujeto'], ind['tarea'])), C.COLUMNAS_CLINICAS].values.astype(np.float32)
    assert not np.isnan(X).any(), 'Faltan características clínicas para algunas imágenes'
    _CACHE['clinico'] = X
    return X


def locales(desc: str, puntos: int):
    """Descriptores locales SIFT u ORB (script 01): (matriz concatenada uint8, desplazamientos por fila)."""
    k = f'loc_{desc}_{puntos}'
    if k not in _CACHE:
        d = np.load(C.DIR_DATOS / 'bovw' / f'{desc}_{puntos}.npz')
        _CACHE[k] = (d['descriptores'], d['desplazamientos'])
    return _CACHE[k]


def power_normalize(X):
    return normalize(np.sign(X) * np.sqrt(np.abs(X)), norm='l2')


class Bloques:
    """Construye la matriz de características de una lista de componentes, ajustando todo lo que
    se ajusta (vocabulario BoVW, PCA por bloque) SOLO con las filas originales de `fit(filas)`.

    Cada componente es un dict:
      {'tipo': 'fijo', 'nombre': 'HOG 16x16', 'pca': True|False, 'grupo': 'descriptor'}
      {'tipo': 'bovw', 'desc': 'SIFT', 'k': 100, 'puntos': 500, 'pnorm': True, 'grupo': 'descriptor'}
      {'tipo': 'cuello', 'clave': 'hsv_efficientnet', 'grupo': 'cuello'}
      {'tipo': 'clinico', 'grupo': 'clinico'}
    """

    def __init__(self, componentes, semilla=C.SEMILLA):
        self.componentes = componentes
        self.semilla = semilla

    # -- ajuste
    def fit(self, filas):
        ind = indice()
        orig = filas[~ind['aumentada'].values[filas]]
        self.estado_ = []
        for c in self.componentes:
            if c['tipo'] == 'fijo' and c.get('pca'):
                X = bloque_fijo(c['nombre'])
                n = min(C.PCA_COMPONENTES, len(orig) - 1, X.shape[1] - 1)
                p = PCA(n_components=n, random_state=self.semilla, svd_solver='randomized')
                p.fit(np.asarray(X[np.sort(orig)], dtype=np.float64))
                self.estado_.append(p)
            elif c['tipo'] == 'bovw':
                D, off = locales(c['desc'], c['puntos'])
                partes = [D[off[i]:off[i + 1]] for i in orig if off[i + 1] > off[i]]
                todos = np.vstack(partes).astype(np.float32)
                rng = np.random.default_rng(self.semilla)
                if len(todos) > C.BOVW_MAX_DESCRIPTORES_KMEANS:
                    todos = todos[rng.choice(len(todos), C.BOVW_MAX_DESCRIPTORES_KMEANS, replace=False)]
                km = MiniBatchKMeans(n_clusters=c['k'], random_state=self.semilla, batch_size=C.BOVW_LOTE_KMEANS,
                                     n_init=3)
                km.fit(todos)
                self.estado_.append(km)
            else:
                self.estado_.append(None)
        return self

    # -- transformación
    def _bovw(self, km, desc, puntos, k, filas):
        D, off = locales(desc, puntos)
        H = np.zeros((len(filas), k), dtype=np.float32)
        # predicción por lotes de filas para no crear matrices enormes
        for a in range(0, len(filas), 512):
            bloque = filas[a:a + 512]
            partes = [D[off[i]:off[i + 1]] for i in bloque]
            largos = [len(p) for p in partes]
            if sum(largos) == 0:
                continue
            etiquetas = km.predict(np.vstack([p for p in partes if len(p)]).astype(np.float32))
            pos = 0
            for j, n in enumerate(largos):
                if n:
                    H[a + j] = np.bincount(etiquetas[pos:pos + n], minlength=k)[:k]
                    pos += n
        s = H.sum(axis=1, keepdims=True)
        return np.divide(H, s, out=np.zeros_like(H), where=s > 0)

    def transform(self, filas):
        partes, self.grupos_ = [], {}
        inicio = 0
        for c, est in zip(self.componentes, self.estado_):
            if c['tipo'] == 'fijo':
                X = np.asarray(bloque_fijo(c['nombre'])[filas])
                if est is not None:
                    X = est.transform(X.astype(np.float64))
            elif c['tipo'] == 'bovw':
                X = self._bovw(est, c['desc'], c['puntos'], c['k'], filas).astype(np.float64)
                if c.get('pnorm'):
                    X = power_normalize(X)
            elif c['tipo'] == 'cuello':
                X = bloque_cuello(c['clave'])[filas].astype(np.float64)
            elif c['tipo'] == 'clinico':
                X = bloque_clinico()[filas].astype(np.float64)
            else:
                raise ValueError(c)
            g = c.get('grupo', 'descriptor')
            fin = inicio + X.shape[1]
            a0, a1 = self.grupos_.get(g, (inicio, inicio))
            self.grupos_[g] = (min(a0, inicio), fin)
            inicio = fin
            partes.append(X)
        return partes[0] if len(partes) == 1 else np.hstack([np.asarray(x, dtype=np.float64) for x in partes])

    def grupos(self):
        return {g: slice(a, b) for g, (a, b) in self.grupos_.items()}


# =============================================================================== clasificadores
def clasificador(nombre, params=None, spw=1.0, n_jobs=1):
    p = dict(C.CONFIG_INICIAL[nombre])
    if params:
        p.update(params)
    if nombre == 'RF':
        return RandomForestClassifier(random_state=C.SEMILLA, n_jobs=n_jobs, **p)
    if nombre == 'LDA':
        if p.get('solver') == 'svd':
            p.pop('shrinkage', None)
        return LinearDiscriminantAnalysis(**p)
    if nombre == 'QDA':
        return QuadraticDiscriminantAnalysis(**p)
    if nombre == 'XGB':
        return XGBClassifier(scale_pos_weight=spw, random_state=C.SEMILLA, n_jobs=n_jobs, verbosity=0, **p)
    raise ValueError(nombre)


def pipeline(pasos, clf, dim):
    """pasos: subconjunto ordenado de ['pnorm', 'scaler', 'pca']."""
    s = []
    for p in pasos:
        if p == 'pnorm':
            s.append(('pnorm', FunctionTransformer(power_normalize)))
        elif p == 'scaler':
            s.append(('scaler', StandardScaler()))
        elif p == 'pca' and dim > C.PCA_UMBRAL:
            s.append(('pca', PCA(n_components=min(C.PCA_COMPONENTES, dim - 1), random_state=C.SEMILLA,
                                 svd_solver='randomized')))
    s.append(('clf', clf))
    return Pipeline(s)


def combinaciones(malla: dict):
    claves = list(malla)
    return [dict(zip(claves, v)) for v in product(*[malla[k] for k in claves])]


# =============================================================================== métricas
def metricas(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    esp = tn / (tn + fp) if tn + fp else 0.0
    return {'Sensibilidad': sens, 'Especificidad': esp,
            'Balanced Accuracy': balanced_accuracy_score(y, pred),
            'F1': f1_score(y, pred, zero_division=0), 'MCC': matthews_corrcoef(y, pred),
            'AUC-ROC': roc_auc_score(y, prob) if len(np.unique(y)) > 1 else np.nan,
            'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)}


def ajustar_y_predecir(pasos, clf, Xtr, ytr, Xev):
    p = pipeline(pasos, clf, Xtr.shape[1])
    p.fit(Xtr, ytr)
    return p.predict_proba(Xev)[:, 1]


# =============================================================================== Rank Sum
def rank_sum(df, entidad, por, metricas=C.METRICAS_RANK_SUM, sufijo='_mean', dimensiones=None, costo=None):
    """Ordena `entidad` dentro de cada grupo de `por` en cada métrica (rango 1 = mejor) y suma los
    rangos. Devuelve también la suma de rangos por métrica.

    El orden final aplica la regla de desempate del protocolo (README, "Criterios de decisión"):
      1. menor suma de rangos (`rank_sum`);
      2. mayor estabilidad: menor `std_prom`, el promedio sobre los grupos de `por` de la desviación
         estándar de las métricas (columnas `<métrica>_std` de `df`; si faltan, se omite este criterio);
      3. mayor simplicidad: menor dimensión, si se pasa `dimensiones` ({entidad: dimensión});
      4. menor costo, si se pasa `costo` ({entidad: número o tupla}; p. ej. (puntos clave, palabras) en BoVW);
      5. nombre (solo para que el orden sea determinista).
    La columna `posicion` sigue reportando los empates de la suma de rangos (método 'min')."""
    cols = [f'{m}{sufijo}' for m in metricas]
    marcos = []
    for _, sub in df.groupby(por):
        r = sub[cols].rank(ascending=False, method='average')
        r[entidad] = sub[entidad].values
        marcos.append(r)
    out = pd.concat(marcos).groupby(entidad)[cols].sum()
    out.columns = [f'rangos_{m}' for m in metricas]
    out['rank_sum'] = out.sum(axis=1)
    out = out.reset_index()
    cols_std = [f'{m}_std' for m in metricas]
    if all(c in df.columns for c in cols_std):
        est = df.assign(_s=df[cols_std].mean(axis=1)).groupby(entidad)['_s'].mean()
        out['std_prom'] = out[entidad].map(est).values
    if dimensiones is not None:
        out['dimension'] = out[entidad].map(dimensiones).values
    costo_t = {k: tuple(np.atleast_1d(v).tolist()) for k, v in costo.items()} if costo is not None else None
    claves = []
    for _, f in out.iterrows():
        k = [round(float(f['rank_sum']), 9)]
        if 'std_prom' in out:
            k.append(round(float(f['std_prom']), 12))
        if dimensiones is not None:
            k.append(float(f['dimension']) if pd.notna(f['dimension']) else np.inf)
        if costo_t is not None:
            k.extend(costo_t.get(f[entidad], (np.inf,)))
        k.append(str(f[entidad]))
        claves.append(tuple(k))
    out = out.iloc[sorted(range(len(out)), key=lambda i: claves[i])].reset_index(drop=True)
    out['posicion'] = out['rank_sum'].round(9).rank(method='min').astype(int)
    return out


def resumen_cv(filas_metricas: pd.DataFrame, claves):
    """Media y desviación de cada métrica por clave (p. ej. Vector y Clasificador)."""
    g = filas_metricas.groupby(claves)[C.METRICAS]
    m, s = g.mean(), g.std(ddof=0)
    m.columns = [f'{c}_mean' for c in m.columns]
    s.columns = [f'{c}_std' for c in s.columns]
    return pd.concat([m, s], axis=1).reset_index()


# =============================================================================== pruebas estadísticas
def friedman_iman_davenport(M: np.ndarray):
    """M: bloques x candidatos (mayor = mejor). Devuelve chi2, F_ID, p (de F_ID), W de Kendall y
    rangos promedio (1 = mejor)."""
    N, k = M.shape
    R = np.apply_along_axis(lambda f: stats.rankdata(-f, method='average'), 1, M)
    chi2 = stats.friedmanchisquare(*[M[:, j] for j in range(k)]).statistic if k > 2 else np.nan
    if k == 2:
        Rj = R.mean(axis=0)
        chi2 = 12 * N / (k * (k + 1)) * (np.sum(Rj ** 2) - k * (k + 1) ** 2 / 4)
    F = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else np.inf
    p = stats.f.sf(F, k - 1, (k - 1) * (N - 1))
    W = chi2 / (N * (k - 1))
    return {'N': N, 'k': k, 'chi2': chi2, 'F_ID': F, 'p': p, 'W': W, 'rangos_promedio': R.mean(axis=0)}


def wilcoxon_holm(M: np.ndarray, nombres, primero: int, contra=None):
    """Wilcoxon bilateral del candidato `primero` frente a los de `contra` (por defecto, todos),
    pareado por bloque, con corrección de Holm."""
    contra = [j for j in range(M.shape[1]) if j != primero] if contra is None else contra
    filas = []
    for j in contra:
        d = M[:, primero] - M[:, j]
        nz = d[d != 0]
        if len(nz) == 0:
            p = 1.0
        else:
            p = stats.wilcoxon(M[:, primero], M[:, j], zero_method='wilcox', alternative='two-sided').pvalue
        filas.append({'frente_a': nombres[j], 'mediana_dif': float(np.median(d)),
                      'mejor_primero': int((d > 0).sum()), 'mejor_otro': int((d < 0).sum()),
                      'empates': int((d == 0).sum()), 'p': float(p)})
    df = pd.DataFrame(filas).sort_values('p').reset_index(drop=True)
    m = len(df)
    ajust = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(df['p'])]))
    df['p_holm'] = ajust
    df['significativo'] = df['p_holm'] < C.ALFA
    return df


def p_minimo_alcanzable(n_bloques: int, n_comparaciones: int) -> float:
    """Menor p de Holm posible: p mínimo bilateral exacto de Wilcoxon (2/2^N) por el número de
    comparaciones (todas las diferencias del mismo signo)."""
    return min(1.0, n_comparaciones * 2.0 / (2 ** n_bloques))


# =============================================================================== bootstrap por sujeto
def bootstrap_por_sujeto(sujetos, y_sujeto: dict, funcion, n=C.N_BOOTSTRAP, semilla=C.SEMILLA):
    """Remuestrea sujetos con reemplazo, estratificando por clase, y aplica `funcion(lista_sujetos)`.
    Devuelve el arreglo de valores (sin NaN)."""
    rng = np.random.default_rng(semilla)
    su = np.array(sorted(set(sujetos)))
    pos = su[[y_sujeto[s] == 1 for s in su]]
    neg = su[[y_sujeto[s] == 0 for s in su]]
    vals = []
    for _ in range(n):
        m = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        v = funcion(m)
        if v is not None and np.isfinite(v).all():
            vals.append(v)
    return np.array(vals)


def filas_de_sujetos(sujetos_fila: np.ndarray, muestra) -> np.ndarray:
    """Índices de filas (con repetición) para una muestra bootstrap de sujetos."""
    por_sujeto = pd.Series(np.arange(len(sujetos_fila))).groupby(sujetos_fila).apply(list).to_dict()
    return np.concatenate([por_sujeto[s] for s in muestra])


# =============================================================================== Shapley exacto por grupos
def valores_coaliciones(m, X, Z, wz, G, nom_g):
    """v(S) de cada imagen y coalición S: probabilidad de EP con los grupos de S tomados de la imagen y los demás
    reemplazados por el fondo `Z` (pesos `wz`), promediada con los pesos de los centros del fondo.
    `G` = {grupo: slice de columnas}; `nom_g` = lista ordenada de los grupos (jugadores)."""
    n_g = len(nom_g)
    coaliciones = [S for r in range(n_g + 1) for S in combinations(range(n_g), r)]
    n, K = len(X), len(Z)
    v = {}
    for S in coaliciones:
        if len(S) == n_g:
            v[S] = m.predict_proba(X)[:, 1]
        elif len(S) == 0:
            v[S] = np.full(n, m.predict_proba(Z)[:, 1] @ wz)
        else:
            Xm = np.repeat(Z[None, :, :], n, axis=0)
            for g in S:
                Xm[:, :, G[nom_g[g]]] = X[:, None, G[nom_g[g]]]
            v[S] = m.predict_proba(Xm.reshape(n * K, -1))[:, 1].reshape(n, K) @ wz
    return v


def shapley_grupos(v, n_g):
    """Valor de Shapley exacto de cada grupo: suma ponderada de v(S + g) - v(S) sobre las coaliciones S sin g."""
    phi = []
    for j in range(n_g):
        otros = [i for i in range(n_g) if i != j]
        tot = 0
        for r in range(n_g):
            w = factorial(r) * factorial(n_g - r - 1) / factorial(n_g)
            for S in combinations(otros, r):
                tot = tot + w * (v[tuple(sorted(S + (j,)))] - v[S])
        phi.append(tot)
    return np.column_stack(phi)
