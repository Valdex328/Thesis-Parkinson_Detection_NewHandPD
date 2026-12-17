# %% [markdown]
# # 01. Descriptores locales SIFT y ORB
# Recalcula, desde las imágenes originales del dataset, los descriptores locales de cada imagen
# (originales y las 10 aumentadas de entrenamiento) para cada máximo de puntos clave de la malla.
# No ajusta ningún vocabulario: eso se hace dentro de cada fold en los scripts 02 y 03.
#
# Antes de extraer, comprueba que el preprocesamiento replicado es idéntico al de
# `01_preprocesamiento`: el HOG 16x16 de unas imágenes debe coincidir con la tabla existente.
#
# Al final (y también cuando los .npz ya existen y no hay nada que extraer; en ese caso se omite la
# verificación) escribe `resultados/01_bovw/puntos_por_imagen.csv`: cuántos puntos clave detecta cada
# descriptor por imagen (mediana, máximo y número y porcentaje de imágenes por encima de 250, 500, 1000 y
# 1500 puntos), leyendo solo los desplazamientos de cada .npz.
#
# Requiere: carpetas `Spiral/` y `Meander/` del dataset en la raíz del repositorio y las tablas de
# descriptores en `tesis_gray_dual_rgb/`. Tiempo estimado: 5 a 15 min por configuración.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
import cv2
from skimage.feature import hog

import config as C
from comun import indice, imagenes_preprocesadas, bloque_fijo, log

# %% configuraciones
ind = indice()
pos = dict(zip(ind['filename'], range(len(ind))))
out = C.DIR_DATOS / 'bovw'
out.mkdir(parents=True, exist_ok=True)
detectores = {}
for p in C.BOVW_PUNTOS:
    detectores[('SIFT', p)] = cv2.SIFT_create(nfeatures=p)
    detectores[('ORB', p)] = cv2.ORB_create(nfeatures=p)

pendientes = [k for k in detectores if not (out / f'{k[0]}_{k[1]}.npz').exists()]
log('configuraciones pendientes:', pendientes)

# %% 1. Verificación del preprocesamiento contra el HOG 16x16 guardado (solo si hay algo que extraer)
if pendientes:
    hog16 = bloque_fijo('HOG 16x16')
    n_ok = n = 0
    for nombre, img in imagenes_preprocesadas():
        if n >= 30:
            break
        if nombre not in pos:
            continue
        h = hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm='L2-Hys',
                feature_vector=True).astype(np.float32)
        n += 1
        n_ok += np.allclose(h, hog16[pos[nombre]], atol=1e-4)
    log(f'verificación HOG 16x16: {n_ok}/{n} imágenes idénticas')
    assert n_ok == n, ('El preprocesamiento replicado no coincide con el de 01_preprocesamiento. '
                       'Revisar parámetros en config.py antes de seguir.')


# %% 2. Extracción (una pasada por imagen para todas las configuraciones)
if pendientes:
    porfila = {k: [None] * len(ind) for k in pendientes}
    vistos = 0
    for nombre, img in imagenes_preprocesadas():
        i = pos.get(nombre)
        if i is None:
            continue
        for k in pendientes:
            _, des = detectores[k].detectAndCompute(img, None)
            if des is None:
                des = np.zeros((0, 128 if k[0] == 'SIFT' else 32), np.uint8)
            # SIFT de OpenCV entrega valores enteros en [0, 255]: uint8 no pierde información
            porfila[k][i] = np.clip(np.rint(des), 0, 255).astype(np.uint8)
        vistos += 1
        if vistos % 500 == 0:
            log(f'  {vistos}/{len(ind)} imágenes')
    faltan = [ind['filename'][i] for i in range(len(ind)) if porfila[pendientes[0]][i] is None]
    assert not faltan, f'{len(faltan)} imágenes del índice no se encontraron en el dataset: {faltan[:5]}'
    for k in pendientes:
        largos = np.array([len(d) for d in porfila[k]])
        desp = np.concatenate([[0], np.cumsum(largos)])
        np.savez(out / f'{k[0]}_{k[1]}.npz', descriptores=np.vstack(porfila[k]), desplazamientos=desp)
        log(f'{k}: {desp[-1]:,} descriptores; media {largos.mean():.0f} por imagen; '
            f'{(largos == 0).sum()} imágenes sin puntos')
        del porfila[k]

# %% 3. Resumen de puntos clave por imagen (solo desplazamientos de cada .npz)
UMBRALES = [250, 500, 1000, 1500]
res_dir = C.DIR_RES / '01_bovw'
res_dir.mkdir(parents=True, exist_ok=True)
originales = ~ind['aumentada'].values
filas = []
for (desc, p) in detectores:
    with np.load(out / f'{desc}_{p}.npz') as d:
        largos = np.diff(d['desplazamientos'])
    assert len(largos) == len(ind), f'{desc}_{p}.npz no está alineado con el índice'
    for conjunto, m in (('todas', np.ones(len(ind), bool)), ('originales', originales)):
        v = largos[m]
        fila = {'descriptor': desc, 'maximo_permitido': p, 'conjunto': conjunto, 'n_imagenes': int(m.sum()),
                'mediana': float(np.median(v)), 'maximo': int(v.max())}
        for u in UMBRALES:
            fila[f'n_mas_de_{u}'] = int((v > u).sum())
            fila[f'pct_mas_de_{u}'] = float(100 * (v > u).mean())
        filas.append(fila)
resumen = pd.DataFrame(filas).sort_values(['descriptor', 'maximo_permitido', 'conjunto'], ascending=[False, True, True])
resumen.to_csv(res_dir / 'puntos_por_imagen.csv', index=False)
print(resumen.to_string(index=False))
log('listo')
