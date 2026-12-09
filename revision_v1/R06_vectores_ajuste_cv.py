# %% [markdown]
# # R06. Vectores multimodales: ajuste de hiperparámetros y validación cruzada repetida
# (obs. 4, 7, 9 y 13 del director)
# - 12 vectores = 3 descriptores (R03) x 4 cuellos de botella (R05) + 3 clínicas.
# - Ajuste: búsqueda en malla con los 5 folds base, criterio MCC, mallas ampliadas, validación con
#   originales; vocabulario BoVW y PCA ajustados dentro de cada fold.
# - Con los hiperparámetros elegidos: validación cruzada repetida 5 x 5 (25 particiones), guardando
#   las métricas por partición y las predicciones fuera de fold.
# - Modelo final de cada vector y clasificador con todo el entrenamiento -> predicciones en prueba.
# - Rank Sum (F1 y MCC, media de las 25 particiones) de vectores y de clasificadores.
# Requiere R00, R02, R03 y R05. Reanudable: cada vector se guarda al terminar. Tiempo: 2 a 4 h.

# %%
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else (os.path.join(os.getcwd(), 'revision_v1') if os.path.isdir('revision_v1') else os.getcwd()))  # noqa
import pandas as pd

import config as C
from comun import filas_prueba, guardar_json, indice, leer_json, log, rank_sum, resumen_cv, y_todas
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos
from vectores import componentes_vector, vectores_seleccionados

out = C.DIR_RES / '04_vectores'
parc = out / '_por_vector'
parc.mkdir(parents=True, exist_ok=True)
ind = indice()
vecs = vectores_seleccionados()
log(f'{len(vecs)} vectores:', list(vecs))

# %% por vector: ajuste -> CV repetida -> prueba (reanudable)
for i, (nombre, (desc, cuello)) in enumerate(vecs.items(), 1):
    clave = nombre.replace(' ', '').replace('+', '__')
    if (parc / f'{clave}_prueba.parquet').exists():
        log(f'[{i}/{len(vecs)}] {nombre}: ya calculado')
        continue
    log(f'[{i}/{len(vecs)}] {nombre}')
    comp = componentes_vector(desc, cuello)
    mejores, malla = ajustar_hiperparametros(comp)
    malla.insert(0, 'Vector', nombre)
    malla['params'] = malla['params'].astype(str)
    malla.to_csv(parc / f'{clave}_malla.csv', index=False)
    params = {c: p for c, (p, _) in mejores.items()}
    guardar_json({'Vector': nombre, 'mejores': {c: {'params': p, 'MCC_malla': v} for c, (p, v) in mejores.items()}},
                 parc / f'{clave}_params.json')
    met, pred = evaluar_candidatos({nombre: (comp, ['scaler'])}, rep=None, params={nombre: params},
                                   guardar_pred=True)
    met.to_csv(parc / f'{clave}_cv.csv', index=False)
    pred.to_parquet(parc / f'{clave}_oof.parquet', index=False)
    te = filas_prueba()
    filas = []
    for c in C.CLASIFICADORES:
        b, modelo = entrenar_final(comp, c, params[c])
        prob = modelo.predict_proba(b.transform(te))[:, 1]
        filas.append(pd.DataFrame({'Candidato': nombre, 'Clasificador': c, 'fila': te, 'prob': prob}))
    pd.concat(filas).to_parquet(parc / f'{clave}_prueba.parquet', index=False)

# %% consolidar
met = pd.concat([pd.read_csv(p) for p in sorted(parc.glob('*_cv.csv'))]).rename(columns={'Candidato': 'Vector'})
oof = pd.concat([pd.read_parquet(p) for p in sorted(parc.glob('*_oof.parquet'))]).rename(columns={'Candidato': 'Vector'})
pru = pd.concat([pd.read_parquet(p) for p in sorted(parc.glob('*_prueba.parquet'))]).rename(columns={'Candidato': 'Vector'})
params = pd.DataFrame([{'Vector': j['Vector'], 'Clasificador': c, 'params': str(v['params']), 'MCC_malla': v['MCC_malla']}
                       for p in sorted(parc.glob('*_params.json')) for j in [leer_json(p)] for c, v in j['mejores'].items()])
malla = pd.concat([pd.read_csv(p) for p in sorted(parc.glob('*_malla.csv'))])
for df in (oof, pru):
    df['filename'] = ind['filename'].values[df['fila']]
    df['sujeto'] = ind['sujeto'].values[df['fila']]
    df['y'] = y_todas()[df['fila']]
met.to_csv(out / 'cv_metricas_por_particion.csv', index=False)
oof.to_parquet(out / 'cv_predicciones_fuera_de_fold.parquet', index=False)
pru.to_csv(out / 'prueba_predicciones.csv', index=False)
params.to_csv(out / 'hiperparametros_elegidos.csv', index=False)
malla.to_csv(out / 'malla_completa.csv', index=False)

# %% resúmenes y Rank Sum (media de las 25 particiones)
res = resumen_cv(met, ['Vector', 'Clasificador'])
res.to_csv(out / 'cv_resumen_25_particiones.csv', index=False)
res0 = resumen_cv(met[met.rep == 0], ['Vector', 'Clasificador'])
res0.to_csv(out / 'cv_resumen_folds_base.csv', index=False)
rs_v = rank_sum(res, 'Vector', 'Clasificador')
rs_c = rank_sum(res, 'Clasificador', 'Vector')
rs_c_todas = rank_sum(res, 'Clasificador', 'Vector', metricas=C.METRICAS)   # descriptivo: las 6 métricas
rs_v.to_csv(out / 'rank_sum_vectores.csv', index=False)
rs_c.to_csv(out / 'rank_sum_clasificadores.csv', index=False)
rs_c_todas.to_csv(out / 'rank_sum_clasificadores_todas_metricas.csv', index=False)
print(rs_v.to_string(index=False))
print(rs_c.to_string(index=False))
sel = {'vector': rs_v['Vector'].iloc[0], 'clasificador': rs_c['Clasificador'].iloc[0],
       'descriptor': vecs[rs_v['Vector'].iloc[0]][0], 'cuello': vecs[rs_v['Vector'].iloc[0]][1],
       'top3_vectores': rs_v['Vector'].head(3).tolist(),
       'params': leer_json(parc / (rs_v['Vector'].iloc[0].replace(' ', '').replace('+', '__') + '_params.json'))
       ['mejores'][rs_c['Clasificador'].iloc[0]]['params']}
guardar_json(sel, out / 'seleccion_sistema.json')
log('sistema seleccionado:', sel)
