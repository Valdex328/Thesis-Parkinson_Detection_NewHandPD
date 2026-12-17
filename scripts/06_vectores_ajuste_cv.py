# %% [markdown]
# # 06. Vectores multimodales: ajuste de hiperparámetros y validación cruzada repetida
# - 12 vectores = 3 descriptores (script 03) x 4 cuellos de botella (script 05) + 3 clínicas.
# - Ajuste: búsqueda en malla con los 5 folds base, criterio MCC, mallas ampliadas, validación con
#   originales; vocabulario BoVW y PCA ajustados dentro de cada fold.
# - Con los hiperparámetros elegidos: validación cruzada repetida 5 x 5 (25 particiones), guardando
#   las métricas por partición y las predicciones fuera de fold.
# - Modelo final de cada vector y clasificador con todo el entrenamiento -> predicciones en prueba.
# - Rank Sum (F1 y MCC, media de las 25 particiones) de vectores y de clasificadores.
# Requiere los scripts 00, 02, 03 y 05. Reanudable: cada vector se guarda al terminar. Tiempo: 2 a 4 h.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import pandas as pd

import config as C
from comun import filas_prueba, guardar_json, indice, leer_json, log, rank_sum, resumen_cv, y_todas
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos
from vectores import componentes_vector, dimension_vector, vectores_seleccionados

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

# %% reajuste parcial (malla ampliada de algunos clasificadores)
# Con TESIS_REAJUSTAR=LDA,QDA,XGB se repiten la búsqueda en malla, la CV 5x5 y la prueba SOLO de esos
# clasificadores y se reemplazan sus filas; los demás (RF) se conservan: las particiones y los Bloques son
# deterministas (mismas semillas), así que sus resultados no cambian.
REAJ = [c for c in os.environ.get('TESIS_REAJUSTAR', '').split(',') if c]
if REAJ:
    marca = '_'.join(sorted(REAJ))
    for i, (nombre, (desc, cuello)) in enumerate(vecs.items(), 1):
        clave = nombre.replace(' ', '').replace('+', '__')
        if (parc / f'{clave}_reajuste_{marca}.ok').exists():
            log(f'[{i}/{len(vecs)}] {nombre}: reajuste ya hecho')
            continue
        log(f'[{i}/{len(vecs)}] {nombre}: reajuste de {REAJ}')
        comp = componentes_vector(desc, cuello)
        mejores, malla_n = ajustar_hiperparametros(comp, clfs=REAJ)
        malla_n.insert(0, 'Vector', nombre)
        malla_n['params'] = malla_n['params'].astype(str)
        malla_v = pd.read_csv(parc / f'{clave}_malla.csv')
        pd.concat([malla_v[~malla_v.Clasificador.isin(REAJ)], malla_n]).to_csv(parc / f'{clave}_malla.csv', index=False)
        pj = leer_json(parc / f'{clave}_params.json')
        for c, (p, v) in mejores.items():
            pj['mejores'][c] = {'params': p, 'MCC_malla': v}
        guardar_json(pj, parc / f'{clave}_params.json')
        params = {c: pj['mejores'][c]['params'] for c in REAJ}
        met_n, pred_n = evaluar_candidatos({nombre: (comp, ['scaler'])}, clfs=REAJ, rep=None,
                                           params={nombre: params}, guardar_pred=True)
        met_v = pd.read_csv(parc / f'{clave}_cv.csv')
        pd.concat([met_v[~met_v.Clasificador.isin(REAJ)], met_n]).to_csv(parc / f'{clave}_cv.csv', index=False)
        oof_v = pd.read_parquet(parc / f'{clave}_oof.parquet')
        pd.concat([oof_v[~oof_v.Clasificador.isin(REAJ)], pred_n]).to_parquet(parc / f'{clave}_oof.parquet', index=False)
        te = filas_prueba()
        filas = []
        for c in REAJ:
            b, modelo = entrenar_final(comp, c, params[c])
            filas.append(pd.DataFrame({'Candidato': nombre, 'Clasificador': c, 'fila': te,
                                       'prob': modelo.predict_proba(b.transform(te))[:, 1]}))
        pru_v = pd.read_parquet(parc / f'{clave}_prueba.parquet')
        pd.concat([pru_v[~pru_v.Clasificador.isin(REAJ)]] + filas).to_parquet(parc / f'{clave}_prueba.parquet',
                                                                            index=False)
        (parc / f'{clave}_reajuste_{marca}.ok').write_text('ok')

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
# desempate (ver comun.rank_sum): suma de rangos, estabilidad, dimensión
dims = {n: dimension_vector(d, k) for n, (d, k) in vecs.items()}
rs_v = rank_sum(res, 'Vector', 'Clasificador', dimensiones=dims)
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
