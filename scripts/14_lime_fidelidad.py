"""
14 · Fidelidad local de LIME en los casos individuales.

El script 10 explica cada predicción con un modelo lineal local por grupos (LIME) y guarda los coeficientes de los
casos individuales en resultados/08_interpretabilidad/lime_casos.csv, pero no la calidad del ajuste local. Este
script vuelve a entrenar el modelo del sistema seleccionado (vector y clasificador, igual que el script 10), repite
LIME en sus casos con las mismas perturbaciones y la misma semilla, comprueba que reproduce los coeficientes y el intercepto
guardados, y calcula el R² ponderado del ajuste local (el «score» de LIME, con los pesos del núcleo).

Solo usa el clasificador seleccionado, que es el de la tabla de casos de LIME de la tesis: con otras versiones de
las bibliotecas, RF y XGBoost pueden no reproducir exactamente sus probabilidades.

También informa, para cada caso, la suma del intercepto y los coeficientes (la predicción del modelo local con los
tres grupos presentes) frente a la probabilidad del modelo.

Salida: resultados/08_interpretabilidad/lime_casos_fidelidad.csv
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import config as C  # noqa: E402
from comun import filas_entrenamiento, filas_prueba, log  # noqa: E402
from motor import entrenar_final  # noqa: E402
from vectores import componentes_vector, seleccion_sistema  # noqa: E402

out = C.DIR_RES / '08_interpretabilidad'
sel = seleccion_sistema()
V, CLF = sel['vector'], sel['clasificador']
params = pd.read_csv(C.DIR_RES / '04_vectores' / 'hiperparametros_elegidos.csv')
params = {r.Clasificador: ast.literal_eval(r.params) for r in params[params.Vector == V].itertuples()}
comp = componentes_vector(sel['descriptor'], sel['cuello'])
tr, te = filas_entrenamiento(), filas_prueba()

b, modelo = entrenar_final(comp, CLF, params[CLF])
modelos = {CLF: modelo}
Xtr, Xte = b.transform(tr), b.transform(te)
G = b.grupos()
gr = list(G)
medias = {g: Xtr[:, sl].mean(axis=0) for g, sl in G.items()}


def lime_grupos(x, m, semilla=C.SEMILLA):
    """Idéntico al del script 10; además devuelve el R² ponderado del ajuste local."""
    r = np.random.default_rng(semilla)
    Z = r.integers(0, 2, size=(C.LIME_PERTURBACIONES, len(gr)))
    Z[0] = 1
    Xp = np.tile(x, (len(Z), 1))
    for j, g in enumerate(gr):
        Xp[Z[:, j] == 0, G[g]] = medias[g]
    pl = m.predict_proba(Xp)[:, 1]
    w = np.exp(-((1 - Z.mean(axis=1)) ** 2) / 0.5)
    reg = Ridge(alpha=1.0).fit(Z, pl, sample_weight=w)
    return reg.coef_, reg.intercept_, reg.score(Z, pl, sample_weight=w)


casos = pd.read_csv(out / 'lime_casos.csv')
casos = casos[casos.Clasificador == CLF]
filas = []
for r in casos.itertuples():
    co, it, r2 = lime_grupos(Xte[r.indice], modelos[r.Clasificador])
    guardado = np.array([getattr(r, g) for g in gr])
    dif = max(np.abs(co - guardado).max(), abs(it - r.intercepto))
    prob = modelos[r.Clasificador].predict_proba(Xte[[r.indice]])[:, 1][0]
    assert abs(prob - r.prob) < 1e-9, f'la probabilidad no coincide en {r.Clasificador}, {r.caso}'
    assert dif < 1e-9, f'LIME no reproduce los coeficientes guardados en {r.Clasificador}, {r.caso} ({dif:.2e})'
    filas.append({'Clasificador': r.Clasificador, 'caso': r.caso, 'filename': r.filename, 'prob': r.prob,
                  'intercepto': it, **dict(zip(gr, co)), 'suma_modelo_local': it + co.sum(),
                  'r2_ponderado': r2, 'dif_max_reproduccion': dif})
res = pd.DataFrame(filas)
res.to_csv(out / 'lime_casos_fidelidad.csv', index=False)
print(res.drop(columns=['filename']).round(4).to_string(index=False))
log('listo: lime_casos_fidelidad.csv')
