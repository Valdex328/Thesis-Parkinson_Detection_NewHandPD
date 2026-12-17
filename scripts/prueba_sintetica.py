"""Prueba de punta a punta del pipeline con datos sintéticos (no usa los datos reales).

Crea una raíz temporal con imágenes de espirales y meandros dibujadas, tablas de descriptores con el
mismo formato que el notebook 01_preprocesamiento, CSV clínicos y cuellos de botella falsos, y ejecuta los
scripts 00 a 11 (el 11 antes del 09; salvo la U-Net, que se entrena en Colab) con mallas y repeticiones reducidas (TESIS_PRUEBA=1).
Además de comprobar que existen las salidas, verifica cálculos: el signo de las diferencias de AUC de la ablación
(vector completo - variante), los valores de Shapley frente a un modelo de valor conocido y que la sensibilidad a los
datos originales revierte las tres variables clínicas.
Uso:  python scripts/prueba_sintetica.py [carpeta]   (la carpeta debe no existir o estar vacía; sin argumento se crea una temporal)
"""
import os
import subprocess
import sys
import tempfile
import zlib
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
raiz = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='tesis_prueba_'))
if raiz.exists() and (not raiz.is_dir() or any(raiz.iterdir())):
    sys.exit(f'ERROR: {raiz} no está vacía; usar una carpeta nueva o vacía (no se reutilizan corridas anteriores)')
raiz.mkdir(parents=True, exist_ok=True)
os.environ['TESIS_PRUEBA'] = '1'
os.environ['TESIS_RAIZ'] = str(raiz)
os.environ.setdefault('TESIS_N_JOBS', '2')
sys.path.insert(0, str(AQUI.parent / 'src'))
import config as C  # noqa: E402
from comun import aumentar, preprocesar, shapley_grupos, valores_coaliciones  # noqa: E402
from skimage.feature import hog  # noqa: E402

rng = np.random.default_rng(0)
N_H, N_P = 10, 10


def comprobar_shapley():
    """Compara `valores_coaliciones` y `shapley_grupos` con modelos de valor conocido: uno lineal (Shapley de cada grupo
    = su contribución respecto al fondo, con su signo) y otro con interacciones (valores v(S) calculados a mano y
    Shapley por promedio sobre todos los órdenes). Intercambiar grupos presentes y ausentes hace fallar ambos."""
    r = np.random.default_rng(1)
    G = {'descriptor': slice(0, 2), 'cuello': slice(2, 4), 'clinico': slice(4, 5)}
    nom_g = list(G)
    n_g = len(nom_g)
    w = r.normal(size=5)

    class Lineal:
        def predict_proba(self, X):
            p = np.asarray(X) @ w
            return np.column_stack([-p, p])

    class Interacciones:
        def predict_proba(self, X):
            X = np.asarray(X)
            p = X @ w + 0.7 * X[:, 0] * X[:, 2] + 0.4 * X[:, 2] * X[:, 4] + 0.3 * X[:, 1] * X[:, 3] * X[:, 4]
            return np.column_stack([-p, p])

    Z = r.normal(size=(4, 5))
    wz = r.random(4)
    wz /= wz.sum()
    X = r.normal(size=(6, 5))
    # lineal: phi_g = w_g . (x_g - promedio ponderado del fondo en g)
    m = Lineal()
    phi = shapley_grupos(valores_coaliciones(m, X, Z, wz, G, nom_g), n_g)
    esp = np.column_stack([(X[:, G[g]] - wz @ Z[:, G[g]]) @ w[G[g]] for g in nom_g])
    assert np.allclose(phi, esp, atol=1e-10), 'Shapley (modelo lineal): no coincide con la contribución de cada grupo'
    # con interacciones: v(S) a mano y Shapley como promedio sobre los 6 órdenes de los grupos
    m = Interacciones()
    v = valores_coaliciones(m, X, Z, wz, G, nom_g)
    v_esp = {}
    for S in v:
        v_esp[S] = np.zeros(len(X))
        for i, x in enumerate(X):
            for k in range(len(Z)):
                z = Z[k].copy()
                for g in S:
                    z[G[nom_g[g]]] = x[G[nom_g[g]]]
                v_esp[S][i] += wz[k] * m.predict_proba(z[None, :])[0, 1]
        assert np.allclose(v[S], v_esp[S], atol=1e-10), f'v(S) incorrecto en la coalición {S}'
    phi = shapley_grupos(v, n_g)
    esp = np.zeros((len(X), n_g))
    ordenes = list(permutations(range(n_g)))
    for orden in ordenes:
        S = ()
        for g in orden:
            S2 = tuple(sorted(S + (g,)))
            esp[:, g] += (v_esp[S2] - v_esp[S]) / len(ordenes)
            S = S2
    assert np.allclose(phi, esp, atol=1e-10), 'Shapley (con interacciones): no coincide con el promedio sobre órdenes'
    assert np.allclose(phi.sum(axis=1) + v[()], v[tuple(range(n_g))], atol=1e-10), 'Shapley no es aditivo'
    print('comprobación de Shapley con modelos de valor conocido: OK', flush=True)


comprobar_shapley()


def dibujar(tipo, temblor, semilla):
    r = np.random.default_rng(semilla)
    img = np.full((300, 300, 3), 245, np.uint8)
    t = np.linspace(0, 6 * np.pi, 600)
    if tipo == 'Spiral':
        x, y = 150 + 4 * t * np.cos(t), 150 + 4 * t * np.sin(t)
    else:
        x = 150 + 100 * np.sign(np.cos(t / 2)) * (t / t.max())
        y = 150 + 100 * np.sign(np.sin(t / 2)) * (t / t.max())
    guia = np.stack([x, y], 1).astype(np.int32)
    cv2.polylines(img, [guia], False, (20, 20, 20), 2)
    trazo = guia + r.normal(0, 1 + 4 * temblor, guia.shape).astype(np.int32)
    cv2.polylines(img, [trazo], False, (200, 60, 40), 2)
    return img


# -------- imágenes
registros = []
for clase, pref, n in ((0, 'H', N_H), (1, 'P', N_P)):
    for s in range(1, n + 1):
        for tipo, carpeta, abrev in (('Spiral', 'Spiral/{}Spiral/{}Spiral', 'sp'),
                                     ('Meander', 'Meander/{}Meander/{}Meander', 'mea')):
            g = 'Healthy' if clase == 0 else 'Patient'
            d = raiz / carpeta.format(g, g)
            d.mkdir(parents=True, exist_ok=True)
            for k in range(1, 5):
                nombre = f'{abrev}{k}-{pref}{s}.jpg'
                cv2.imwrite(str(d / nombre), dibujar(tipo, clase + rng.random() * 0.3, zlib.crc32(nombre.encode()) % 10000))
                registros.append((nombre, clase, tipo, f'{pref}{s}', d / nombre))
suj = sorted({r[3] for r in registros})
lab = {s: int(s.startswith('P')) for s in suj}
from sklearn.model_selection import train_test_split  # noqa: E402
_, te_s = train_test_split(suj, test_size=0.3, stratify=[lab[s] for s in suj], random_state=42)
te_s = set(te_s)

# -------- descriptores (mismo formato que 01)
filas, hog16, sob, aleat = [], [], [], {}


def sobel_hist(img, grid=(1, 1), n=32):
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = (mag / mag.max() * 255).astype(np.uint8)
    h, w = mag.shape
    out = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            reg = mag[i * h // grid[0]:(i + 1) * h // grid[0], j * w // grid[1]:(j + 1) * w // grid[1]]
            hh, _ = np.histogram(reg, bins=n, range=(0, 255))
            out.append(hh / (hh.sum() + 1e-8))
    return np.concatenate(out).astype(np.float32)


for nombre, clase, tipo, s, ruta in registros:
    img = preprocesar(ruta)
    split = 'test' if s in te_s else 'train'
    variantes = [(nombre, img, False, 'original')]
    if split == 'train':
        variantes += [(n2, im, True, 'aug') for n2, im in aumentar(img, Path(nombre).stem)]
    for n2, im, aug, at in variantes:
        filas.append({'filename': n2, 'label': clase, 'group': 'Patient' if clase else 'Healthy', 'task': tipo,
                      'split': split, 'is_augmented': aug, 'aug_type': at})
        hog16.append(hog(im, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                         block_norm='L2-Hys', feature_vector=True).astype(np.float32))
        sob.append((sobel_hist(im), sobel_hist(im, (4, 4))))
meta = pd.DataFrame(filas)
C.DIR_DESCRIPTORES.mkdir(parents=True, exist_ok=True)
y = meta['label'].values


def guardar(nombre, X, pref):
    df = pd.concat([meta, pd.DataFrame(X, columns=[f'{pref}_{i}' for i in range(X.shape[1])])], axis=1)
    df.to_parquet(C.DIR_DESCRIPTORES / f'{nombre}.parquet', index=False)


guardar('hog_16x16_features', np.array(hog16), 'hog')
guardar('sobel_hist_1x1_features', np.array([a for a, _ in sob]), 'sob')
guardar('sobel_hist_4x4_features', np.array([b for _, b in sob]), 'sob4')
for nombre, dim in (('hog_8x8_features', 600), ('hog_4x4_features', 900)):
    guardar(nombre, rng.normal(size=(len(meta), dim)).astype(np.float32) + y[:, None] * 0.05, 'h')

# -------- clínicos y CSV originales / corregidos
# Correcciones sintéticas (filas de `suj`, en las dos tareas): una edad, y géneros y manos invertidos en los originales
EDICIONES_ORIGINALES = {(0,): ('AGE', 999), (1, len(suj) - 1): ('GENDER', None), (2, len(suj) - 1): ('RIGH/LEFT-HANDED', None)}
C.DIR_CLINICOS.mkdir(parents=True, exist_ok=True)
for t, abrev in (('spiral', 'sp'), ('meander', 'mea')):
    cl = pd.DataFrame({'_ID_EXAM': suj, 'GENDER_ENC': rng.integers(0, 2, len(suj)),
                       'HAND_ENC': rng.integers(0, 2, len(suj)),
                       'AGE': [int(rng.normal(58 if lab[s] else 43, 8)) for s in suj]})
    cl.to_csv(C.DIR_CLINICOS / f'clinical_features_{t}.csv', index=False)
    fix = pd.DataFrame({'_ID_EXAM': suj, 'IMAGE_NAME': [f'{abrev}1-{s}.jpg' for s in suj], 'ID_PATIENT': range(len(suj)),
                        'CLASS_TYPE': [lab[s] for s in suj],
                        'GENDER': np.where(cl['GENDER_ENC'] == 0, 'M', 'F'),
                        'RIGH/LEFT-HANDED': np.where(cl['HAND_ENC'] == 0, 'R', 'L'), 'AGE': cl['AGE']})
    orig = fix.copy()
    invertir = {'M': 'F', 'F': 'M', 'R': 'L', 'L': 'R'}
    for filas_e, (col, valor) in EDICIONES_ORIGINALES.items():
        for j in filas_e:
            orig.loc[j, col] = valor if valor is not None else invertir[orig.loc[j, col]]
    fix.to_csv(C.CSV_CLINICOS_FIXED[t], index=False)
    orig.to_csv(C.CSV_CLINICOS_ORIGINALES[t], index=False)

# -------- cuellos de botella falsos (como los producirían los notebooks de la U-Net)
for clave, ruta in C.CUELLOS.items():
    ruta.parent.mkdir(parents=True, exist_ok=True)
    X = rng.normal(size=(len(meta), 256)).astype(np.float32) + y[:, None] * rng.uniform(0.05, 0.3)
    tr, te_ = meta.split.values == 'train', meta.split.values == 'test'
    np.savez(ruta, train_features=X[tr], train_labels=y[tr], train_filenames=meta.filename.values[tr],
             train_groups=meta.group.values[tr], test_features=X[te_], test_labels=y[te_],
             test_filenames=meta.filename.values[te_], test_groups=meta.group.values[te_])
print('datos sintéticos en', raiz, '| imágenes:', len(meta))

# -------- ejecutar el flujo
import json  # noqa: E402
for paso in ['00_particiones', '01_bovw_descriptores_locales', '02_bovw_malla', '03_descriptores_seleccion']:
    print(f'\n=================== {paso}', flush=True)
    subprocess.run([sys.executable, str(AQUI / f'{paso}.py')], check=True)
# simular metricas_prueba.json de la U-Net con los sujetos de validación del script 00
val = sorted(pd.read_csv(C.DIR_RES / '00_particiones' / 'particiones.csv').query('val_unet')['sujeto'])
for clave, ruta in C.METRICAS_SEGMENTACION.items():
    json.dump({'lr_elegida': 1e-4, 'mejor_epoca': 10, 'val_sujetos': val, 'prueba_dice': 0.9, 'prueba_iou': 0.8,
               'n_parametros': 3026011}, open(ruta, 'w'))
# el 09 (sensibilidad a los datos originales) necesita las correcciones del 11 (en el repositorio real ya están versionadas)
for paso in ['11_csv_clinicos', '05_unet_seleccion', '06_vectores_ajuste_cv', '07_pruebas_estadisticas',
             '08_evaluacion_final', '09_control_edad', '10_interpretabilidad']:
    print(f'\n=================== {paso}', flush=True)
    subprocess.run([sys.executable, str(AQUI / f'{paso}.py')], check=True)
# el 01 vuelve a correr sin nada que extraer: solo debe reescribir el resumen de puntos por imagen
print('\n=================== 01_bovw_descriptores_locales (solo resumen de puntos)', flush=True)
subprocess.run([sys.executable, str(AQUI / '01_bovw_descriptores_locales.py')], check=True)

# -------- comprobar que existen todas las salidas
esperadas = ['01_bovw/puntos_por_imagen.csv', '04_vectores/rank_sum_vectores.csv',
             '07_control_edad/ablacion_predicciones_prueba.csv', '07_control_edad/ablacion_predicciones_oof.parquet',
             '07_control_edad/ablacion_metricas_por_particion.csv', '07_control_edad/ablacion_diferencias.csv',
             '07_control_edad/ablacion_aporte_grupos.csv', '07_control_edad/ablacion_grupos.csv',
             '07_control_edad/edad_por_particion.csv', '07_control_edad/edad_mann_whitney_entrenamiento_vs_prueba.json',
             '07_control_edad/subconjunto_38_o_mas.json', '07_control_edad/ridge_edad.csv',
             '07_control_edad/ridge_edad_desde_cuello.json', '07_control_edad/sensibilidad_datos_originales.csv',
             '08_interpretabilidad/shap_grupos_por_imagen.csv', '08_interpretabilidad/importancia_grupos.csv',
             '08_interpretabilidad/pdp.csv', '08_interpretabilidad/pdp_cambio.csv']
faltan = [e for e in esperadas if not (C.DIR_RES / e).exists()]
assert not faltan, f'Faltan salidas: {faltan}'
ab = pd.read_csv(C.DIR_RES / '07_control_edad' / 'ablacion_grupos.csv')
assert len(ab) == 6 and 'descriptor + clínicas' in set(ab['variante']), 'La ablación debe tener 6 variantes'
sh = pd.read_csv(C.DIR_RES / '08_interpretabilidad' / 'shap_grupos_por_imagen.csv')
assert sh['error_aditividad'].max() < 1e-6, 'Shapley por grupos no es aditivo'

# -------- comprobaciones de cálculo
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from comun import bloque_clinico, filas_entrenamiento, filas_prueba, indice, leer_json, y_todas  # noqa: E402
ctrl = C.DIR_RES / '07_control_edad'

# (a) diferencias de AUC de la ablación recalculadas desde las predicciones en prueba, con su signo (completo - variante)
pr = pd.read_csv(ctrl / 'ablacion_predicciones_prueba.csv')
dif = pd.read_csv(ctrl / 'ablacion_diferencias.csv')
auc = {v: roc_auc_score(g['y'], g['prob']) for v, g in pr.groupby('variante')}
assert len(dif) == 5 and set(dif['variante']) == set(auc) - {'vector completo'}
esperadas = []
for f in dif.itertuples():
    esp = auc['vector completo'] - auc[f.variante]
    esperadas.append(esp)
    assert f.comparacion == f'vector completo - {f.variante}'
    assert abs(f.dif_auc_prueba - esp) < 1e-9, (f'{f.comparacion}: la diferencia de AUC del CSV ({f.dif_auc_prueba:.6f}) no coincide '
                                                f'con la recalculada (vector completo - variante = {esp:.6f})')
    assert bool(f.ic_excluye_cero) == bool(f.ic_inf > 1e-12 or f.ic_sup < -1e-12), f'{f.comparacion}: ic_excluye_cero'
assert max(abs(e) for e in esperadas) > 1e-6, 'Las variantes tienen el mismo AUC: la prueba del signo no distinguiría nada'
print('diferencias de AUC de la ablación (signo completo - variante): OK', flush=True)

# (c) la sensibilidad a los datos originales revierte género, mano y edad
ind, clin, y = indice(), bloque_clinico(), y_todas()
base = ind['filename'].str.replace(r'(_.*)?\.[A-Za-z0-9]+$', '', regex=True)
nombres = {col: {f'{a}1-{suj[j]}' for a in ('sp', 'mea') for j in filas_e}
           for filas_e, (col, _) in EDICIONES_ORIGINALES.items()}
esperado = {'GENDER_ENC': int(base.isin(nombres['GENDER']).sum()), 'HAND_ENC': int(base.isin(nombres['RIGH/LEFT-HANDED']).sum()),
            'AGE': int(base.isin(nombres['AGE']).sum())}
assert all(v > 0 for v in esperado.values())
revertidas = leer_json(ctrl / 'sensibilidad_filas_revertidas.json')
assert revertidas == esperado, f'Filas revertidas {revertidas}; se esperaban {esperado}'
tr, te = filas_entrenamiento(), filas_prueba()
sens = pd.read_csv(ctrl / 'sensibilidad_datos_originales.csv')
assert len(sens) == 4 and set(sens['datos']) == {'corregidos', 'originales'}
edad_c = clin[:, [C.COLUMNAS_CLINICAS.index('AGE')]]
edad_o = edad_c.copy()
edad_o[base.isin(nombres['AGE']).values, 0] = 999
for nombre, X in (('corregidos', edad_c), ('originales', edad_o)):
    p = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    fila = sens[(sens['datos'] == nombre) & (sens['entrada'] == 'edad sola (LDA)')].iloc[0]
    assert abs(fila['AUC_prueba'] - roc_auc_score(y[te], p)) < 1e-9, f'Edad sola ({nombre}): AUC en prueba distinto del recalculado'
print('sensibilidad a los datos originales (género, mano y edad revertidos): OK', flush=True)
print('\nPRUEBA COMPLETA OK. Resultados en', C.DIR_RES)
