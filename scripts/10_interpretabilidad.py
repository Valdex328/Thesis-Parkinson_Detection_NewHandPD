# %% [markdown]
# # 10. Interpretabilidad por grupos del sistema seleccionado
# Vector seleccionado en el script 06 con los 4 clasificadores (hiperparámetros del script 06), entrenados con todo el
# entrenamiento; técnicas sobre el conjunto de prueba, por grupo (descriptor, cuello, clínico):
# - Permutación de grupo (caída del AUC, 20 repeticiones, semilla 42), 160 imágenes.
# - Shapley exacto por grupos (3 jugadores: descriptor, cuello, clínico; 8 coaliciones; función = probabilidad de EP;
#   los grupos ausentes se reemplazan por el fondo: k-means de 50 sobre el entrenamiento, promediando la predicción
#   con los pesos de sus centros), para las 160 imágenes de prueba. Se verifica la aditividad por imagen
#   (suma + valor base = probabilidad). Importancia = media de |S_g|.
# - LIME por grupos (2000 perturbaciones, Ridge alfa = 1, núcleo exponencial), 160 imágenes; casos:
#   acierto confiado, falso positivo, caso límite, falso negativo (con el umbral de Youden del script 08).
# - ICE/PDP sobre la proyección en la primera componente principal de cada grupo (15 puntos, p5-p95), con una muestra
#   de 100 imágenes de prueba (sin duplicados); el PDP promedia solo esa muestra, no los casos individuales.
# Requiere los scripts 06 y 08. Tiempo: 10 a 30 min (LIME es lo más lento).

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import ast
from itertools import combinations
from math import factorial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

import config as C
from comun import filas_entrenamiento, filas_prueba, indice, leer_json, log, y_todas
from motor import entrenar_final
from vectores import componentes_vector, seleccion_sistema

out = C.DIR_RES / '08_interpretabilidad'
out.mkdir(parents=True, exist_ok=True)
sel = seleccion_sistema()
V = sel['vector']
umb = leer_json(C.DIR_RES / '06_evaluacion_final' / 'umbral_youden.json')['youden_por_clasificador']
params = pd.read_csv(C.DIR_RES / '04_vectores' / 'hiperparametros_elegidos.csv')
params = {r.Clasificador: ast.literal_eval(r.params) for r in params[params.Vector == V].itertuples()}
comp = componentes_vector(sel['descriptor'], sel['cuello'])
ind = indice()
tr, te = filas_entrenamiento(), filas_prueba()
y = y_todas()
yte = y[te]
nombres_te = ind['filename'].values[te]

modelos = {}
for c in C.CLASIFICADORES:
    b, m = entrenar_final(comp, c, params[c])
    modelos[c] = m
Xtr, Xte = b.transform(tr), b.transform(te)   # los Bloques son iguales para los 4 (mismas filas y semilla)
G = b.grupos()
log('grupos:', {k: (v.start, v.stop) for k, v in G.items()})

# %% permutación de grupo
rng = np.random.default_rng(C.SEMILLA)
filas = []
for c, m in modelos.items():
    base = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    for g, sl in G.items():
        caidas = []
        for _ in range(C.PERM_REPETICIONES):
            Xp = Xte.copy()
            Xp[:, sl] = Xte[rng.permutation(len(Xte)), sl]
            caidas.append(base - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))
        filas.append({'Clasificador': c, 'tecnica': 'permutacion', 'grupo': g, 'valor': np.mean(caidas),
                      'std': np.std(caidas), 'auc_base': base})

# %% Shapley exacto por grupos (3 jugadores), 160 imágenes
# Muestra de 100 imágenes para las curvas ICE/PDP (misma semilla y mismos valores que antes).
idx_shap = np.random.default_rng(C.SEMILLA).choice(len(Xte), size=min(C.SHAP_MUESTRA, len(Xte)), replace=False)
fondo = shap.kmeans(Xtr, C.SHAP_FONDO)
Z = np.asarray(fondo.data, dtype=np.float64)
wz = np.asarray(fondo.weights, dtype=np.float64)
wz = wz / wz.sum()
nom_g = list(G)
n_g = len(nom_g)
coaliciones = [S for r in range(n_g + 1) for S in combinations(range(n_g), r)]


def valores_coaliciones(m, X):
    """v(S) de cada imagen y coalición S: probabilidad de EP con los grupos de S tomados de la imagen y los demás
    reemplazados por el fondo, promediada con los pesos de los centros del fondo."""
    n, K = len(X), len(Z)
    v = {}
    for S in coaliciones:
        if len(S) == n_g:
            v[S] = m.predict_proba(X)[:, 1]
        elif len(S) == 0:
            v[S] = np.full(n, m.predict_proba(Z)[:, 1] @ wz)
        else:
            Xm = np.repeat(Z[None, :, :], n, axis=0)
            for g in S:
                Xm[:, :, G[nom_g[g]]] = X[:, None, G[nom_g[g]]]
            v[S] = m.predict_proba(Xm.reshape(n * K, -1))[:, 1].reshape(n, K) @ wz
    return v


def shapley_grupos(v):
    """Valor de Shapley exacto de cada grupo: suma ponderada de v(S + g) - v(S) sobre las coaliciones S sin g."""
    phi = []
    for j in range(n_g):
        otros = [i for i in range(n_g) if i != j]
        tot = 0
        for r in range(n_g):
            w = factorial(r) * factorial(n_g - r - 1) / factorial(n_g)
            for S in combinations(otros, r):
                tot = tot + w * (v[tuple(sorted(S + (j,)))] - v[S])
        phi.append(tot)
    return np.column_stack(phi)


shap_filas = []
err_max = 0.0
for c, m in modelos.items():
    log('Shapley por grupos', c)
    v = valores_coaliciones(m, Xte)
    phi = shapley_grupos(v)
    base = v[()]
    prob = v[tuple(range(n_g))]
    err = np.abs(phi.sum(axis=1) + base - prob)
    err_max = max(err_max, float(err.max()))
    log(f'  aditividad {c}: error máximo {err.max():.2e}')
    df_c = pd.DataFrame({'Clasificador': c, 'filename': nombres_te, 'y': yte, 'prob': prob, 'valor_base': base,
                         **{f'S_{g}': phi[:, j] for j, g in enumerate(nom_g)}, 'error_aditividad': err})
    shap_filas.append(df_c)
    for j, g in enumerate(nom_g):
        filas.append({'Clasificador': c, 'tecnica': 'shap', 'grupo': g, 'valor': np.abs(phi[:, j]).mean(),
                      'std': np.abs(phi[:, j]).std(), 'media_con_signo': phi[:, j].mean()})
log(f'aditividad de Shapley: error máximo sobre las 160 imágenes y los 4 clasificadores = {err_max:.2e}')
assert err_max < 1e-6, 'La suma de los valores de Shapley más el valor base no reproduce la probabilidad'
pd.concat(shap_filas, ignore_index=True).to_csv(out / 'shap_grupos_por_imagen.csv', index=False)

# %% LIME por grupos (160 imágenes)
medias = {g: Xtr[:, sl].mean(axis=0) for g, sl in G.items()}
gr = list(G)


def lime_grupos(x, m, semilla=C.SEMILLA):
    r = np.random.default_rng(semilla)
    Z = r.integers(0, 2, size=(C.LIME_PERTURBACIONES, len(gr)))
    Z[0] = 1
    Xp = np.tile(x, (len(Z), 1))
    for j, g in enumerate(gr):
        Xp[Z[:, j] == 0, G[g]] = medias[g]
    pl = m.predict_proba(Xp)[:, 1]
    w = np.exp(-((1 - Z.mean(axis=1)) ** 2) / 0.5)
    reg = Ridge(alpha=1.0).fit(Z, pl, sample_weight=w)
    return reg.coef_, reg.intercept_


lime_rows, casos_rows = [], []
for c, m in modelos.items():
    log('LIME', c)
    p = m.predict_proba(Xte)[:, 1]
    u = umb[c]
    pred = (p >= u).astype(int)
    coefs = []
    for i in range(len(Xte)):
        co, it = lime_grupos(Xte[i], m)
        coefs.append(co)
        lime_rows.append({'Clasificador': c, 'filename': nombres_te[i], 'y': yte[i], 'prob': p[i], 'intercepto': it,
                          **dict(zip(gr, co))})
    coefs = np.array(coefs)
    for j, g in enumerate(gr):
        filas.append({'Clasificador': c, 'tecnica': 'lime', 'grupo': g, 'valor': np.abs(coefs[:, j]).mean(),
                      'std': np.abs(coefs[:, j]).std()})
    # casos individuales (umbral de Youden del clasificador)
    casos = {}
    ok = np.where(pred == yte)[0]
    fp = np.where((pred == 1) & (yte == 0))[0]
    fn = np.where((pred == 0) & (yte == 1))[0]
    if len(ok):
        casos['acierto confiado'] = ok[np.argmax(np.abs(p[ok] - u))]
    if len(fp):
        casos['falso positivo'] = fp[np.argmax(p[fp])]
    casos['caso limite'] = int(np.argmin(np.abs(p - u)))
    if len(fn):
        casos['falso negativo'] = fn[np.argmin(p[fn])]
    for t, i in casos.items():
        r = [x for x in lime_rows if x['Clasificador'] == c and x['filename'] == nombres_te[i]][0]
        casos_rows.append({'Clasificador': c, 'caso': t, 'indice': int(i), 'umbral': u, **r})

imp = pd.DataFrame(filas)
imp.to_csv(out / 'importancia_grupos.csv', index=False)
pd.DataFrame(lime_rows).to_csv(out / 'lime_160_imagenes.csv', index=False)
pd.DataFrame(casos_rows).to_csv(out / 'lime_casos.csv', index=False)
print(imp.pivot_table(index=['tecnica', 'grupo'], columns='Clasificador', values='valor').round(3))

# %% ICE / PDP sobre la primera componente principal de cada grupo
pcas = {g: PCA(n_components=1, random_state=C.SEMILLA).fit(Xtr[:, sl]) for g, sl in G.items()}
ice_rows = []
fig, ax = plt.subplots(len(modelos), len(G), figsize=(5 * len(G), 3.6 * len(modelos)), squeeze=False)
casos_df = pd.DataFrame(casos_rows)
for fi, (c, m) in enumerate(modelos.items()):
    for co, (g, sl) in enumerate(G.items()):
        s_tr = pcas[g].transform(Xtr[:, sl]).ravel()
        grid = np.linspace(*np.percentile(s_tr, [5, 95]), C.ICE_PUNTOS)
        rec = pcas[g].inverse_transform(grid.reshape(-1, 1))
        # (indice, tipo): la muestra de SHAP y, aparte, los casos individuales. Si un caso también está en la muestra,
        # se registra dos veces, una como 'muestra' y otra con el nombre del caso (antes quedaba solo como 'muestra').
        filas_ice = [(int(i), 'muestra') for i in idx_shap] + \
            [(int(i), t) for i, t in zip(casos_df[casos_df.Clasificador == c]['indice'], casos_df[casos_df.Clasificador == c]['caso'])]
        for i, tipo in filas_ice:
            Xg = np.tile(Xte[i], (len(grid), 1))
            Xg[:, sl] = rec
            pr = m.predict_proba(Xg)[:, 1]
            for gv, pv in zip(grid, pr):
                ice_rows.append({'Clasificador': c, 'grupo': g, 'indice': int(i), 'tipo': tipo, 'meta': gv, 'prob': pv})
        dfi = pd.DataFrame([r for r in ice_rows if r['Clasificador'] == c and r['grupo'] == g])
        for i, h in dfi[dfi.tipo == 'muestra'].groupby('indice'):
            ax[fi, co].plot(h['meta'], h['prob'], color='#90CAF9', lw=0.5, alpha=0.5)
        pdp = dfi[dfi.tipo == 'muestra'].groupby('meta')['prob'].mean()
        ax[fi, co].plot(pdp.index, pdp.values, color='#0D47A1', lw=2.5)
        for t, h in dfi[dfi.tipo != 'muestra'].groupby('tipo'):
            ax[fi, co].plot(h['meta'], h['prob'], ls='--', lw=1.5, label=t)
        ax[fi, co].set_title(f'{c} — {g}', fontsize=9)
        ax[fi, co].set_ylim(-0.02, 1.02)
ax[0, -1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(out / 'ice_pdp.png', dpi=150)
ice = pd.DataFrame(ice_rows)
ice.to_csv(out / 'ice_curvas.csv', index=False)
# PDP: solo las filas 'muestra', sin duplicados (cada imagen de la muestra cuenta una vez; los casos no entran)
muestra = ice[ice.tipo == 'muestra']
assert not muestra.duplicated(['Clasificador', 'grupo', 'indice', 'meta']).any(), 'Hay imágenes repetidas en la muestra del PDP'
assert (muestra.groupby(['Clasificador', 'grupo'])['indice'].nunique() == len(idx_shap)).all()
pdp = muestra.groupby(['Clasificador', 'grupo', 'meta'])['prob'].mean().reset_index()
pdp.to_csv(out / 'pdp.csv', index=False)
pdp.groupby(['Clasificador', 'grupo'])['prob'].agg(lambda s: s.max() - s.min()).rename('cambio_pdp') \
    .reset_index().to_csv(out / 'pdp_cambio.csv', index=False)
log('cambio del PDP, LDA clínico:', round(float(pdp[(pdp.Clasificador == 'LDA') & (pdp.grupo == 'clinico')]['prob'].agg(lambda s: s.max() - s.min())), 3))
log('listo')
