# %% [markdown]
# # 18. Selección de la variante de U-Net sin los sujetos con imágenes repetidas
# Repite la etapa del script 05 (4 clasificadores con configuración inicial sobre cada cuello de botella, folds
# base, Rank Sum de F1 y MCC) retirando P4, P25 y P16 del entrenamiento y de la validación (se conserva una copia
# de cada grupo: P1 y P14), como el script 15 en los descriptores. Las U-Net no se reentrenan: los cuellos de
# botella son los mismos del script 05; ninguno de los sujetos retirados estaba en la validación interna de la
# U-Net. El peso de clase de XGBoost se recalcula sin los retirados.
# Control: con todos los sujetos reproduce `03_unet/unet_metricas_por_fold.csv`.
# Salida: resultados/14_unet_sin_copias. Tiempo: 5 a 10 min.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import numpy as np
import pandas as pd

import config as C
import comun
import motor
from comun import filas_entrenamiento, guardar_json, indice, log, rank_sum, resumen_cv, y_todas

SIN_COPIAS = ['P4', 'P25', 'P16']
out = C.DIR_RES / '14_unet_sin_copias'
out.mkdir(parents=True, exist_ok=True)
suj = indice()['sujeto'].values
candidatos = {k: ([{'tipo': 'cuello', 'clave': k, 'grupo': 'cuello'}], ['scaler']) for k in C.CUELLOS}
original = comun.particiones

# %% control: todos los sujetos
ref = pd.read_csv(C.DIR_RES / '03_unet' / 'unet_metricas_por_fold.csv')
met_todos, _ = motor.evaluar_candidatos(candidatos, rep=0)
k = ['Candidato', 'Clasificador', 'rep', 'fold']
cmp = met_todos.merge(ref, on=k, suffixes=('', '_ref'))
control = {m: float((cmp[m] - cmp[m + '_ref']).abs().max()) for m in ['F1', 'MCC', 'AUC-ROC']}
log('control:', control)


# %% sin copias
def particiones_sin_copias(rep=None):
    return [(r, f, ent[~np.isin(suj[ent], SIN_COPIAS)], val[~np.isin(suj[val], SIN_COPIAS)])
            for r, f, ent, val in original(rep)]


tr = filas_entrenamiento()
y = y_todas()[tr[~np.isin(suj[tr], SIN_COPIAS)]]
spw = float((y == 0).sum() / max(int((y == 1).sum()), 1))
motor.particiones = particiones_sin_copias
motor.spw_entrenamiento = lambda: spw
met_sin, _ = motor.evaluar_candidatos(candidatos, rep=0)
motor.particiones, motor.spw_entrenamiento = original, comun.spw_entrenamiento

# %% Rank Sum y comparación
tabla, rs = [], {}
for nombre, met in [('todos', met_todos), ('sin_copias', met_sin)]:
    met.to_csv(out / f'unet_metricas_por_fold_{nombre}.csv', index=False)
    res = resumen_cv(met, ['Candidato', 'Clasificador'])
    res.to_csv(out / f'unet_resumen_cv_{nombre}.csv', index=False)
    rs[nombre] = rank_sum(res, 'Candidato', 'Clasificador')
    rs[nombre].to_csv(out / f'unet_rank_sum_{nombre}.csv', index=False)
comp = rs['todos'][['Candidato', 'rank_sum', 'posicion']].merge(
    rs['sin_copias'][['Candidato', 'rank_sum', 'posicion']], on='Candidato', suffixes=('_todos', '_sin_copias'))
comp.to_csv(out / 'unet_rank_sum_comparacion.csv', index=False)
guardar_json({'sujetos_retirados': SIN_COPIAS, 'spw_sin_copias': spw, 'control_diferencia_maxima': control,
              'reproduce': max(control.values()) < 1e-9,
              'primero_todos': rs['todos'].Candidato.iloc[0], 'primero_sin_copias': rs['sin_copias'].Candidato.iloc[0],
              'mismo_orden': rs['todos'].Candidato.tolist() == rs['sin_copias'].Candidato.tolist()},
             out / 'unet_seleccion_sin_copias.json')
print(comp.to_string(index=False))
