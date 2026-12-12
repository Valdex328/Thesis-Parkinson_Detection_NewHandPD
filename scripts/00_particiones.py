# %% [markdown]
# # 00. Particiones congeladas
# Crea `resultados/00_particiones/particiones.csv` con, por sujeto: clase, partición
# (entrenamiento o prueba), fold en cada repetición de la validación cruzada (r0 = folds base de
# `folds_base.csv`) y si pertenece a la validación interna de la U-Net. Todos los demás scripts leen este archivo.
# Se ejecuta una sola vez (tarda segundos).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C
from comun import indice, log, guardar_json

ind = indice()
suj = (ind.groupby('sujeto').agg(label=('label', 'first'), split=('split', 'first')).reset_index())
tr = suj[suj.split == 'train'].reset_index(drop=True)
log(f'sujetos: {len(suj)}  (entrenamiento {len(tr)}, prueba {(suj.split == "test").sum()})')

# %% folds base: los de `folds_base.csv` si el archivo existe; si no, StratifiedKFold con semilla 42
folds = pd.DataFrame({'sujeto': tr['sujeto']})
if C.FOLDS_BASE_CSV.exists():
    base = pd.read_csv(C.FOLDS_BASE_CSV)
    mapa = dict(zip(base['sujeto'], base['Fold']))
    assert set(mapa) == set(tr['sujeto']), 'folds_base.csv no coincide con los sujetos de entrenamiento'
    folds['fold_r0'] = folds['sujeto'].map(mapa).astype(int)
    log('fold_r0 = folds base (folds_base.csv)')
else:
    skf = StratifiedKFold(C.K_FOLDS, shuffle=True, random_state=C.SEMILLA)
    f = np.zeros(len(tr), int)
    for i, (_, v) in enumerate(skf.split(tr, tr['label']), 1):
        f[v] = i
    folds['fold_r0'] = f
    log('fold_r0 creado con StratifiedKFold (no se encontró folds_base.csv)')

for r in range(1, C.N_REPETICIONES):
    skf = StratifiedKFold(C.K_FOLDS, shuffle=True, random_state=C.SEMILLA + r)
    f = np.zeros(len(tr), int)
    for i, (_, v) in enumerate(skf.split(tr, tr['label']), 1):
        f[v] = i
    folds[f'fold_r{r}'] = f

# %% validación interna de la U-Net: 8 sujetos del entrenamiento, estratificados por clase
_, val_unet = train_test_split(tr['sujeto'], test_size=C.N_VAL_UNET, stratify=tr['label'], random_state=C.SEMILLA)
suj = suj.merge(folds, on='sujeto', how='left')
suj['val_unet'] = suj['sujeto'].isin(set(val_unet))
suj = suj.sort_values(['split', 'label', 'sujeto'], ascending=[False, True, True])
out = C.DIR_RES / '00_particiones'
out.mkdir(parents=True, exist_ok=True)
suj.to_csv(out / 'particiones.csv', index=False)

resumen = {
    'sujetos_entrenamiento': int(len(tr)), 'sujetos_prueba': int((suj.split == 'test').sum()),
    'val_unet': sorted(val_unet.tolist()),
    'val_unet_por_clase': suj[suj.val_unet].groupby('label').size().to_dict(),
    'sujetos_por_fold_r0': folds['fold_r0'].value_counts().sort_index().to_dict(),
}
guardar_json(resumen, out / 'resumen_particiones.json')
log('listo:', out / 'particiones.csv')
print('Sujetos de validación interna de la U-Net (pegar en VAL_SUJETOS_MANUAL de los notebooks de la U-Net):', sorted(val_unet.tolist()))
