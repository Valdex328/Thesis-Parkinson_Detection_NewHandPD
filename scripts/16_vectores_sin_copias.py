# %% [markdown]
# # 16. Verificación de la etapa de vectores multimodales frente a las imágenes repetidas
# Sin las copias (script 15), el tercer descriptor seleccionado pasa a ser SIFT-BoVW + Sobel-Hist Global
# en lugar de HOG 8x8. Este script responde si eso habría cambiado el sistema seleccionado:
# - construye los 4 vectores SIFT-BoVW + Sobel-Hist Global x 4 cuellos de botella con EXACTAMENTE el
#   procedimiento del script 06 (búsqueda en malla con los folds base, CV repetida 5 x 5, modelo final);
# - los compara con los 12 vectores del script 06 (16 en total) con todos los sujetos de validación y
#   sin los sujetos con imágenes repetidas en entrenamiento (P1, P4, P25, P14, P16) en la validación.
# Modos:
#   --control   repite la CV de 'otsu_resnet + HOG 8x8' con LDA y QDA y la compara con el script 06
#   (sin arg.)  corrida completa (reanudable por vector) y análisis
#   --analizar  solo el análisis (si los 4 vectores ya están calculados)
# Salida: resultados/12_vectores_sin_copias (o TESIS_SALIDA_16).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import ast
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from comun import (filas_prueba, friedman_iman_davenport, guardar_json, indice, log, metricas, rank_sum,
                   resumen_cv, wilcoxon_holm, y_todas)
from motor import ajustar_hiperparametros, entrenar_final, evaluar_candidatos
from vectores import componentes_vector, dimension_vector, nombre_vector

NUEVO = 'SIFT-BoVW + Sobel-Hist Global'
SISTEMA = 'otsu_resnet + HOG 8x8'
COPIAS_VALIDACION = ['P1', 'P4', 'P25', 'P14', 'P16']   # sujetos con imágenes repetidas dentro de entrenamiento
PRUEBA_REPETIDOS = ['P26', 'P13', 'P27']                 # sujetos de prueba con imágenes repetidas
ORIG = C.DIR_RES / '04_vectores'
out = Path(os.environ.get('TESIS_SALIDA_16', C.DIR_RES / '12_vectores_sin_copias'))
parc = out / '_por_vector'
parc.mkdir(parents=True, exist_ok=True)
ind = indice()


def clave(nombre):
    return nombre.replace(' ', '').replace('+', '__')


def separar(nombre):
    """'otsu_resnet + SIFT-BoVW + HOG 8x8' -> ('SIFT-BoVW + HOG 8x8', 'otsu_resnet')."""
    cuello, desc = nombre.split(' + ', 1)
    return desc, cuello


def anotar(df):
    df = df.rename(columns={'Candidato': 'Vector'})
    df['filename'] = ind['filename'].values[df['fila']]
    df['sujeto'] = ind['sujeto'].values[df['fila']]
    df['y'] = y_todas()[df['fila']]
    return df


# %% control
def control():
    params = pd.read_csv(ORIG / 'hiperparametros_elegidos.csv')
    clfs = ['LDA', 'QDA']
    p = {c: ast.literal_eval(params[(params.Vector == SISTEMA) & (params.Clasificador == c)].params.iloc[0])
         for c in clfs}
    desc, cuello = separar(SISTEMA)
    met, _ = evaluar_candidatos({SISTEMA: (componentes_vector(desc, cuello), ['scaler'])}, clfs=clfs, rep=None,
                                params={SISTEMA: p})
    ref = pd.read_csv(ORIG / 'cv_metricas_por_particion.csv')
    k = ['Clasificador', 'rep', 'fold']
    cmp = met.merge(ref[ref.Vector == SISTEMA], on=k, suffixes=('', '_ref'))
    assert len(cmp) == 50, len(cmp)
    dif = {m: float(np.nanmax(np.abs(cmp[m] - cmp[f'{m}_ref']))) for m in ['F1', 'MCC', 'AUC-ROC']}
    guardar_json({'vector': SISTEMA, 'clasificadores': clfs, 'diferencia_maxima': dif,
                  'reproduce': max(dif.values()) < 1e-9}, out / 'control_reproduccion.json')
    log('control:', dif)
    sys.exit(0 if max(dif.values()) < 1e-9 else 2)


# %% corrida: mismo bucle que el script 06 para los 4 vectores nuevos
def correr():
    nuevos = {nombre_vector(NUEVO, k): (NUEVO, k) for k in C.CUELLOS}
    for i, (nombre, (desc, cuello)) in enumerate(nuevos.items(), 1):
        cl = clave(nombre)
        if (parc / f'{cl}_prueba.parquet').exists():
            log(f'[{i}/{len(nuevos)}] {nombre}: ya calculado')
            continue
        log(f'[{i}/{len(nuevos)}] {nombre}')
        comp = componentes_vector(desc, cuello)
        mejores, malla = ajustar_hiperparametros(comp)
        malla.insert(0, 'Vector', nombre)
        malla['params'] = malla['params'].astype(str)
        malla.to_csv(parc / f'{cl}_malla.csv', index=False)
        params = {c: p for c, (p, _) in mejores.items()}
        guardar_json({'Vector': nombre, 'mejores': {c: {'params': p, 'MCC_malla': v} for c, (p, v) in mejores.items()}},
                     parc / f'{cl}_params.json')
        met, pred = evaluar_candidatos({nombre: (comp, ['scaler'])}, rep=None, params={nombre: params},
                                       guardar_pred=True)
        met.to_csv(parc / f'{cl}_cv.csv', index=False)
        pred.to_parquet(parc / f'{cl}_oof.parquet', index=False)
        te = filas_prueba()
        filas = []
        for c in C.CLASIFICADORES:
            b, modelo = entrenar_final(comp, c, params[c])
            filas.append(pd.DataFrame({'Candidato': nombre, 'Clasificador': c, 'fila': te,
                                       'prob': modelo.predict_proba(b.transform(te))[:, 1]}))
        pd.concat(filas).to_parquet(parc / f'{cl}_prueba.parquet', index=False)


# %% análisis
def calcular(df):
    filas = []
    for (v, c, r, f), g in df.groupby(['Vector', 'Clasificador', 'rep', 'fold']):
        m = metricas(g.y.values, (g.prob.values >= C.UMBRAL_DEFECTO).astype(int), g.prob.values)
        filas.append({'Vector': v, 'Clasificador': c, 'rep': r, 'fold': f, **m})
    return pd.DataFrame(filas)


def analizar():
    nuevos = sorted(parc.glob('*_oof.parquet'))
    assert len(nuevos) == len(C.CUELLOS), f'faltan vectores nuevos: {len(nuevos)}/{len(C.CUELLOS)}'
    oof_n = anotar(pd.concat([pd.read_parquet(p) for p in nuevos]))
    oof_o = pd.read_parquet(ORIG / 'cv_predicciones_fuera_de_fold.parquet')
    oof = pd.concat([oof_o, oof_n[oof_o.columns]], ignore_index=True)
    vecs = sorted(oof.Vector.unique())
    dims = {n: dimension_vector(*separar(n)) for n in vecs}
    log(f'{len(vecs)} vectores')

    # control: con los 12 vectores originales y todos los sujetos se reproduce el Rank Sum del script 06
    rs_ref = pd.read_csv(ORIG / 'rank_sum_vectores.csv')
    met_o = calcular(oof_o)
    rs_o = rank_sum(resumen_cv(met_o, ['Vector', 'Clasificador']), 'Vector', 'Clasificador',
                    dimensiones={n: dims[n] for n in met_o.Vector.unique()})
    chk = rs_o.merge(rs_ref, on='Vector', suffixes=('', '_ref'))
    control_rs = bool((chk.rank_sum == chk.rank_sum_ref).all())
    log('control Rank Sum de los 12 vectores originales:', control_rs)

    resumen = {'control_rank_sum_12_originales': control_rs, 'vectores_nuevos': sorted(oof_n.Vector.unique()),
               'copias_fuera_de_validacion': COPIAS_VALIDACION, 'variantes': {}}
    tablas_lda = []
    for nombre, sub in [('todos', oof), ('sin_copias_validacion', oof[~oof.sujeto.isin(COPIAS_VALIDACION)])]:
        met = calcular(sub)
        met['particion'] = met.rep * 5 + met.fold
        res = resumen_cv(met, ['Vector', 'Clasificador'])
        rs_v = rank_sum(res, 'Vector', 'Clasificador', dimensiones=dims)
        rs_c = rank_sum(res, 'Clasificador', 'Vector')
        rs_v['nuevo'] = rs_v.Vector.str.endswith(NUEVO)
        res.to_csv(out / f'cv_resumen_16_vectores_{nombre}.csv', index=False)
        rs_v.to_csv(out / f'rank_sum_16_vectores_{nombre}.csv', index=False)
        rs_c.to_csv(out / f'rank_sum_clasificadores_{nombre}.csv', index=False)
        # Friedman y Wilcoxon-Holm de los vectores con LDA (MCC por partición), primero = mejor del Rank Sum
        orden = rs_v.Vector.tolist()
        piv = met[met.Clasificador == 'LDA'].pivot_table(index='particion', columns='Vector', values='MCC')[orden]
        fr = friedman_iman_davenport(piv.values)
        wh = wilcoxon_holm(piv.values, orden, 0)
        wh.to_csv(out / f'wilcoxon_holm_vectores_lda_{nombre}.csv', index=False)
        # el sistema frente al mejor vector nuevo, con LDA
        mejor_nuevo = rs_v[rs_v.nuevo].Vector.iloc[0]
        ws = wilcoxon_holm(piv[[SISTEMA, mejor_nuevo]].values, [SISTEMA, mejor_nuevo], 0)
        lda = res[res.Clasificador == 'LDA'].set_index('Vector')[['AUC-ROC_mean', 'AUC-ROC_std', 'MCC_mean',
                                                                    'MCC_std', 'F1_mean']]
        tablas_lda.append(lda.add_prefix(nombre + '_'))
        resumen['variantes'][nombre] = {
            'sujetos_validacion': int(sub.sujeto.nunique()),
            'vector_1': rs_v.Vector.iloc[0], 'top3': orden[:3],
            'posicion_sistema': int(rs_v.loc[rs_v.Vector == SISTEMA, 'posicion'].iloc[0]),
            'rank_sum_sistema': float(rs_v.loc[rs_v.Vector == SISTEMA, 'rank_sum'].iloc[0]),
            'mejor_nuevo': mejor_nuevo,
            'posicion_mejor_nuevo': int(rs_v.loc[rs_v.Vector == mejor_nuevo, 'posicion'].iloc[0]),
            'rank_sum_mejor_nuevo': float(rs_v.loc[rs_v.Vector == mejor_nuevo, 'rank_sum'].iloc[0]),
            'clasificador_1': rs_c.Clasificador.iloc[0],
            'friedman_vectores_lda': {'p': float(fr['p']), 'W': float(fr['W'])},
            'wilcoxon_sistema_vs_mejor_nuevo_lda': {'mediana_dif': float(ws.mediana_dif.iloc[0]),
                                                    'p': float(ws.p.iloc[0])},
        }
        log(f'== {nombre}')
        print(rs_v[['Vector', 'rank_sum', 'posicion', 'nuevo']].to_string(index=False))
        print(rs_c[['Clasificador', 'rank_sum', 'posicion']].to_string(index=False))
    pd.concat(tablas_lda, axis=1).sort_values('todos_MCC_mean', ascending=False).to_csv(out / 'lda_16_vectores.csv')

    # prueba (umbral 0,5, por imagen) de los vectores nuevos, con todos y sin los sujetos repetidos de prueba
    pru = anotar(pd.concat([pd.read_parquet(p) for p in sorted(parc.glob('*_prueba.parquet'))]))
    filas = []
    for (v, c), g in pru.groupby(['Vector', 'Clasificador']):
        for nombre, h in [('todos', g), ('sin_repetidos', g[~g.sujeto.isin(PRUEBA_REPETIDOS)])]:
            m = metricas(h.y.values, (h.prob.values >= C.UMBRAL_DEFECTO).astype(int), h.prob.values)
            filas.append({'Vector': v, 'Clasificador': c, 'prueba': nombre, **m})
    pd.DataFrame(filas).to_csv(out / 'prueba_vectores_nuevos.csv', index=False)
    guardar_json(resumen, out / 'verificacion.json')
    log('resumen:', resumen)


# %%
if __name__ == '__main__':
    if '--control' in sys.argv:
        control()
    if '--analizar' not in sys.argv:
        correr()
    analizar()
