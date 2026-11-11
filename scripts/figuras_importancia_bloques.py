#!/usr/bin/env python
"""
Redibuja las figuras de importancia por bloque (permutacion y SHAP) con el MISMO ORDEN de filas en
todas las subgraficas, de arriba hacia abajo: clinico, descriptor, bottleneck (no por importancia).

Lee los CSV que guardan los notebooks de interpretabilidad (Seccion 9), sin recalcular nada, desde --dir:
  permutacion_bloques_<vector>_todos.csv       (media y std de la caida de AUC)
  shap_firmado_por_imagen_<vector>_todos.csv   (|SHAP| por bloque en las 100 imagenes)
  interpretabilidad_resumen_bloques.csv        (control de las medias)
y escribe, en la misma carpeta y con el mismo estilo de las figuras originales (2x2: RF, LDA, QDA, XGB):
  block_permutation_importance_<vector>_todos.png
  block_shap_importance_<vector>_todos.png
Las figuras ICE/PDP no se tocan.

Uso (con el .venv; las rutas por defecto se resuelven desde la raiz del repositorio):
    python scripts/figuras_importancia_bloques.py                      # vector final (HOG 16x16)
    python scripts/figuras_importancia_bloques.py --dir resultados/extra_top3/interpretabilidad \
        --vectores vector_descseg-otsu_hsv_efficientnet_HOG8x8 vector_descseg-otsu_hsv_efficientnet_SIFT_Sobel
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # raiz del repositorio (este archivo esta en scripts/)
ORDEN_ARRIBA_ABAJO = ['clinico', 'descriptor', 'bottleneck']
CLASIFICADORES = ['RF', 'LDA', 'QDA', 'XGB']                    # mismo orden de subgraficas que el original
VECTORES = ['vector_descseg-otsu_hsv_efficientnet_HOG16x16']


def barras(ax, df, color, xlabel, titulo):
    d = df.set_index('bloque').loc[ORDEN_ARRIBA_ABAJO[::-1]]   # barh dibuja la primera fila abajo
    ax.barh(d.index, d['media'], xerr=d['std'], color=color)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(titulo, fontsize=10)


def figura(tabla, color, xlabel, suptitulo, ruta):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, clf in zip(axes.ravel(), CLASIFICADORES):
        barras(ax, tabla[tabla['Clasificador'] == clf], color, xlabel, clf)
    fig.suptitle(suptitulo, fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=str(ROOT / 'resultados' / '04_interpretabilidad'), help='carpeta con los CSV y donde se escriben las figuras')
    ap.add_argument('--vectores', nargs='*', default=VECTORES)
    args = ap.parse_args()
    out_dir = Path(args.dir)

    resumen = pd.read_csv(out_dir / 'interpretabilidad_resumen_bloques.csv').set_index(['Vector', 'Clasificador'])
    for v in args.vectores:
        # permutacion: media y std (poblacional) de la caida de AUC en 20 repeticiones
        p = pd.read_csv(out_dir / f'permutacion_bloques_{v}_todos.csv')
        tp = p.rename(columns={'caida_AUC_media': 'media', 'caida_AUC_std': 'std'})[['Clasificador', 'bloque', 'media', 'std']]
        # SHAP: media y std (muestral, como block_shap.std() del notebook) de |SHAP| por bloque en las 100 imagenes
        s = pd.read_csv(out_dir / f'shap_firmado_por_imagen_{v}_todos.csv')
        filas = []
        for clf, g in s.groupby('Clasificador'):
            for b in ORDEN_ARRIBA_ABAJO:
                filas.append({'Clasificador': clf, 'bloque': b, 'media': g[f'abs_shap_{b}'].mean(), 'std': g[f'abs_shap_{b}'].std()})
        ts = pd.DataFrame(filas)
        # control: las medias coinciden con interpretabilidad_resumen_bloques.csv
        for clf in CLASIFICADORES:
            for b in ORDEN_ARRIBA_ABAJO:
                m_shap = ts[(ts['Clasificador'] == clf) & (ts['bloque'] == b)]['media'].iloc[0]
                m_perm = tp[(tp['Clasificador'] == clf) & (tp['bloque'] == b)]['media'].iloc[0]
                assert abs(m_shap - resumen.loc[(v, clf), f'shap_importancia_{b}']) < 1e-9, (v, clf, b, 'SHAP')
                assert abs(m_perm - resumen.loc[(v, clf), f'perm_importancia_{b}']) < 1e-9, (v, clf, b, 'permutacion')
        figura(tp, '#1976D2', 'Caida en AUC-ROC al permutar el bloque', f'Importancia por bloque — permutacion\n{v}',
               out_dir / f'block_permutation_importance_{v}_todos.png')
        figura(ts, '#43A047', 'Media de |SHAP| agregado por bloque', f'Importancia por bloque — SHAP\n{v}',
               out_dir / f'block_shap_importance_{v}_todos.png')
        print(f'{v}: permutacion y SHAP redibujadas (orden arriba->abajo: {", ".join(ORDEN_ARRIBA_ABAJO)})')


if __name__ == '__main__':
    main()
