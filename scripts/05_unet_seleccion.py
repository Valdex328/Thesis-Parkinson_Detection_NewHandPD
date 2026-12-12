# %% [markdown]
# # 05. Selección del cuello de botella de la U-Net
# Con los cuellos de botella de la U-Net reentrenada sin el conjunto de prueba (notebooks 03 y 04, en Colab):
# validación cruzada de los 4 clasificadores con configuración inicial (folds base, validación con
# originales) y Rank Sum (F1 y MCC). Reúne también el Dice y el IoU en prueba de cada variante.
# Requiere el script 00 y los 4 `bottleneck_features.npz` en datos/unet/. Tiempo: 5 a 10 min.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import pandas as pd

import config as C
from comun import guardar_json, leer_json, log, particiones_df, rank_sum, resumen_cv
from motor import evaluar_candidatos

out = C.DIR_RES / '03_unet'
out.mkdir(parents=True, exist_ok=True)

# %% métricas de segmentación y comprobación de la validación interna
val_r00 = sorted(particiones_df().query('val_unet')['sujeto'])
seg = []
for clave, ruta in C.METRICAS_SEGMENTACION.items():
    if not ruta.exists():
        log(f'AVISO: falta {ruta}')
        continue
    m = leer_json(ruta)
    if sorted(m['val_sujetos']) != val_r00:
        log(f'AVISO: {clave} usó otros sujetos de validación interna: {m["val_sujetos"]} (script 00: {val_r00})')
    seg.append({'Variante': clave, 'lr_elegida': m['lr_elegida'], 'mejor_epoca': m['mejor_epoca'],
                'Dice_prueba': m['prueba_dice'], 'IoU_prueba': m['prueba_iou'], 'n_parametros': m['n_parametros']})
pd.DataFrame(seg).to_csv(out / 'unet_segmentacion_prueba.csv', index=False)
print(pd.DataFrame(seg).to_string(index=False))

# %% validación cruzada de los cuellos de botella
candidatos = {k: ([{'tipo': 'cuello', 'clave': k, 'grupo': 'cuello'}], ['scaler']) for k in C.CUELLOS}
met, _ = evaluar_candidatos(candidatos, rep=0)
met.to_csv(out / 'unet_metricas_por_fold.csv', index=False)
res = resumen_cv(met, ['Candidato', 'Clasificador'])
res.to_csv(out / 'unet_resumen_cv.csv', index=False)
rs = rank_sum(res, 'Candidato', 'Clasificador')
rs.to_csv(out / 'unet_rank_sum.csv', index=False)
print(rs.to_string(index=False))
guardar_json({'orden': rs['Candidato'].tolist(), 'mejor': rs['Candidato'].iloc[0]}, out / 'unet_seleccion.json')
log('mejor cuello de botella:', rs['Candidato'].iloc[0])
