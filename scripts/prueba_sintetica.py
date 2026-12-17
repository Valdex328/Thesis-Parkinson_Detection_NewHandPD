"""Prueba de punta a punta del pipeline con datos sintéticos (no usa los datos reales).

Crea una raíz temporal con imágenes de espirales y meandros dibujadas, tablas de descriptores con el
mismo formato que el notebook 01_preprocesamiento, CSV clínicos y cuellos de botella falsos, y ejecuta los
scripts 00 a 11 (el 11 antes del 09; salvo la U-Net, que se entrena en Colab) con mallas y repeticiones reducidas (TESIS_PRUEBA=1).
Uso:  python scripts/prueba_sintetica.py [carpeta_temporal]
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
raiz = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='tesis_prueba_'))
raiz.mkdir(parents=True, exist_ok=True)
os.environ['TESIS_PRUEBA'] = '1'
os.environ['TESIS_RAIZ'] = str(raiz)
os.environ.setdefault('TESIS_N_JOBS', '2')
sys.path.insert(0, str(AQUI.parent / 'src'))
import config as C  # noqa: E402
from comun import aumentar, preprocesar  # noqa: E402
from skimage.feature import hog  # noqa: E402

rng = np.random.default_rng(0)
N_H, N_P = 10, 10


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
                cv2.imwrite(str(d / nombre), dibujar(tipo, clase + rng.random() * 0.3, hash(nombre) % 10000))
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
C.DIR_CLINICOS.mkdir(parents=True, exist_ok=True)
for t, abrev in (('spiral', 'sp'), ('meander', 'mea')):
    cl = pd.DataFrame({'_ID_EXAM': suj, 'GENDER_ENC': rng.integers(0, 2, len(suj)),
                       'HAND_ENC': rng.integers(0, 2, len(suj)),
                       'AGE': [int(rng.normal(58 if lab[s] else 43, 8)) for s in suj]})
    cl.to_csv(C.DIR_CLINICOS / f'clinical_features_{t}.csv', index=False)
    fix = pd.DataFrame({'_ID_EXAM': suj, 'IMAGE_NAME': [f'{abrev}1-{s}.jpg' for s in suj], 'ID_PATIENT': range(len(suj)),
                        'CLASS_TYPE': [lab[s] for s in suj], 'GENDER': ['M'] * len(suj),
                        'RIGH/LEFT-HANDED': ['R'] * len(suj), 'AGE': cl['AGE']})
    orig = fix.copy()
    orig.loc[0, 'AGE'] = 999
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
# el 09 (sensibilidad a los datos originales) necesita las correcciones del 11, que puede correr en cualquier momento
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
print('\nPRUEBA COMPLETA OK. Resultados en', C.DIR_RES)
