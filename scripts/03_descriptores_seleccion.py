# %% [markdown]
# # 03. Selección de descriptores de visión artificial (23 candidatos)
# Con el vocabulario BoVW elegido en el script 02 y ajustado dentro de cada fold, y con la PCA de las
# fusiones ajustada dentro de cada fold. Validación con originales.
# Se eligen los 3 de menor Rank Sum (F1 y MCC, 4 clasificadores con configuración inicial).
# Requiere los scripts 00, 01 y 02. Tiempo estimado: 1 a 2 h (los candidatos con HOG 4x4 corren en serie).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import config as C
from comun import guardar_json, leer_json, log, rank_sum, resumen_cv
from motor import evaluar_candidatos

out = C.DIR_RES / '02_descriptores'
out.mkdir(parents=True, exist_ok=True)
bovw = leer_json(C.DIR_RES / '01_bovw' / 'bovw_eleccion.json')


def componente(nombre, en_fusion):
    if nombre in C.DESCRIPTORES_BOVW:
        d = nombre.split('-')[0]
        return {'tipo': 'bovw', 'desc': d, 'k': bovw[d]['k'], 'puntos': bovw[d]['puntos'],
                'pnorm': en_fusion, 'grupo': 'descriptor'}
    # en las fusiones, PCA a 200 por bloque si el descriptor tiene más de 99 dimensiones
    return {'tipo': 'fijo', 'nombre': nombre, 'pca': en_fusion and nombre != 'Sobel-Hist Global',
            'grupo': 'descriptor'}


candidatos = {}
for n in C.DESCRIPTORES_BOVW + list(C.DESCRIPTORES_FIJOS):
    pasos = ['pnorm', 'scaler', 'pca'] if n in C.DESCRIPTORES_BOVW else ['scaler', 'pca']
    candidatos[n] = ([componente(n, False)], pasos)
for par in C.FUSIONES:
    candidatos[' + '.join(par)] = ([componente(n, True) for n in par], ['scaler', 'pca'])
log(f'{len(candidatos)} candidatos')

met, _ = evaluar_candidatos(candidatos, rep=0)
met.to_csv(out / 'descriptores_metricas_por_fold.csv', index=False)
res = resumen_cv(met, ['Candidato', 'Clasificador'])
res.to_csv(out / 'descriptores_resumen_cv.csv', index=False)
rs = rank_sum(res, 'Candidato', 'Clasificador')
rs.to_csv(out / 'descriptores_rank_sum.csv', index=False)
print(rs.head(10).to_string(index=False))

top = rs['Candidato'].head(C.N_DESCRIPTORES_SELECCION).tolist()
guardar_json({'seleccionados': top, 'bovw': bovw,
              'empate_en_el_corte': bool(len(rs) > 3 and rs['rank_sum'].iloc[2] == rs['rank_sum'].iloc[3])},
             out / 'descriptores_seleccion.json')
log('seleccionados:', top)
