# %% [markdown]
# # 02. Malla de BoVW con validación cruzada
# Para SIFT y ORB, y para cada combinación de tamaño de vocabulario (10 a 300) y máximo de
# puntos clave (250 a 2000): el vocabulario (k-means) se ajusta dentro de cada fold con las
# imágenes originales de entrenamiento del fold; los 4 clasificadores con la configuración inicial
# se validan con las originales del fold de validación. Se elige la combinación de menor Rank Sum
# (F1 y MCC) por descriptor. El conjunto de prueba no interviene.
# Requiere los scripts 00 y 01. Tiempo estimado: 30 a 60 min.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
from itertools import product

import config as C
from comun import guardar_json, log, rank_sum, resumen_cv
from motor import evaluar_candidatos

out = C.DIR_RES / '01_bovw'
out.mkdir(parents=True, exist_ok=True)

candidatos = {}
for desc, k, p in product(['SIFT', 'ORB'], C.BOVW_K, C.BOVW_PUNTOS):
    comp = [{'tipo': 'bovw', 'desc': desc, 'k': k, 'puntos': p, 'pnorm': False, 'grupo': 'descriptor'}]
    # mismo pipeline que un BoVW individual: power normalization -> escalador -> PCA si dim > 99
    candidatos[f'{desc}|k={k}|puntos={p}'] = (comp, ['pnorm', 'scaler', 'pca'])

log(f'{len(candidatos)} combinaciones de BoVW')
met, _ = evaluar_candidatos(candidatos, rep=0)
met[['Descriptor', 'k', 'puntos']] = met['Candidato'].str.extract(r'(\w+)\|k=(\d+)\|puntos=(\d+)')
met.to_csv(out / 'bovw_metricas_por_fold.csv', index=False)

# %% Rank Sum por descriptor y elección
res = resumen_cv(met, ['Candidato', 'Descriptor', 'k', 'puntos', 'Clasificador'])
res.to_csv(out / 'bovw_resumen_cv.csv', index=False)
eleccion = {}
for desc in ['SIFT', 'ORB']:
    sub = res[res.Descriptor == desc]
    # desempates (ver comun.rank_sum): estabilidad, luego simplicidad (menos palabras, k) y por último costo
    # (menos puntos clave y, luego, menos palabras)
    costo = {c: (int(p), int(k)) for c, p, k in sub[['Candidato', 'puntos', 'k']].drop_duplicates().itertuples(index=False)}
    dimension = {c: int(k) for c, k in sub[['Candidato', 'k']].drop_duplicates().itertuples(index=False)}
    rs = rank_sum(sub, 'Candidato', 'Clasificador', dimensiones=dimension, costo=costo)
    rs.to_csv(out / f'bovw_rank_sum_{desc}.csv', index=False)
    mejor = rs.iloc[0]['Candidato']
    _, k, p = mejor.split('|')
    eleccion[desc] = {'k': int(k.split('=')[1]), 'puntos': int(p.split('=')[1]),
                      'rank_sum': float(rs.iloc[0]['rank_sum'])}
    log(desc, '->', eleccion[desc])
    print(rs.head(5).to_string(index=False))
guardar_json({**eleccion, 'antes': {'SIFT': {'k': 100, 'puntos': 500}, 'ORB': {'k': 100, 'puntos': 500},
                                    'criterio_antes': 'desempeño en el conjunto de prueba'}},
             out / 'bovw_eleccion.json')
log('listo:', out / 'bovw_eleccion.json')
