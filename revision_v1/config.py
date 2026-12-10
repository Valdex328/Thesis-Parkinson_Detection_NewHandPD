"""Configuración única de la revisión V1 (correcciones del director, diciembre de 2026).

Todos los scripts de `revision_v1/` leen de aquí: semillas, rutas, mallas, criterio de ajuste y
número de repeticiones. Para una prueba rápida con datos sintéticos se define la variable de
entorno REVISION_PRUEBA=1 (ver `prueba_sintetica.py`), que reduce mallas y repeticiones.
"""
import os
from pathlib import Path

PRUEBA = os.environ.get('REVISION_PRUEBA', '0') == '1'

# ---------------------------------------------------------------------------- rutas
# Raíz del repositorio (donde está requirements.txt). En la prueba sintética se cambia con
# REVISION_RAIZ para no tocar los datos reales.
RAIZ = Path(os.environ.get('REVISION_RAIZ') or next(
    p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    if (p / 'requirements.txt').exists()))

# Datos de entrada (ya existentes en el laboratorio)
DIR_DESCRIPTORES = RAIZ / 'tesis_gray_dual_rgb'          # HOG y Sobel (idénticos en tesis_gray_single)
if not DIR_DESCRIPTORES.exists() and (RAIZ / 'tesis_gray_single').exists():
    DIR_DESCRIPTORES = RAIZ / 'tesis_gray_single'
DIR_CLINICOS = RAIZ / 'tesis_features'                    # clinical_features_{spiral,meander}.csv
CSV_CLINICOS_FIXED = {'spiral': RAIZ / 'Spiral' / 'NewSpiral_fixed.csv',
                      'meander': RAIZ / 'Meander' / 'NewMeander_fixed.csv'}
# Carpeta con los CSV ORIGINALES de NewHandPD (sin corregir), para documentar las correcciones.
# Ajustar si están en otra ubicación del laboratorio.
CSV_CLINICOS_ORIGINALES = {'spiral': RAIZ / 'Spiral' / 'NewSpiral.csv',
                           'meander': RAIZ / 'Meander' / 'NewMeander.csv'}

# Estructura del dataset original (imágenes), igual que 01_preprocesamiento
ESTRUCTURA_DATASET = {
    'Spiral/HealthySpiral/HealthySpiral': {'label': 0, 'task': 'Spiral'},
    'Spiral/PatientSpiral/PatientSpiral': {'label': 1, 'task': 'Spiral'},
    'Meander/HealthyMeander/HealthyMeander': {'label': 0, 'task': 'Meander'},
    'Meander/PatientMeander/PatientMeander': {'label': 1, 'task': 'Meander'},
}

# Salidas pesadas (no se versionan) y resultados (sí se versionan)
DIR_DATOS = RAIZ / 'revision_v1_datos'
DIR_RES = RAIZ / 'resultados_v2'
for _d in (DIR_DATOS, DIR_RES):
    _d.mkdir(parents=True, exist_ok=True)

# Cuellos de botella NUEVOS (U-Net reentrenada sin el conjunto de prueba). Se descargan de
# Drive a estas rutas (ver README_revision_v1.md, paso 4).
DIR_UNET = DIR_DATOS / 'unet'
CUELLOS = {
    'otsu_efficientnet': DIR_UNET / 'efficientnet_gray_single' / 'bottleneck_features.npz',
    'otsu_resnet': DIR_UNET / 'resnet_gray_single' / 'bottleneck_features.npz',
    'hsv_efficientnet': DIR_UNET / 'efficientnet_gray_dual_rgb' / 'bottleneck_features.npz',
    'hsv_resnet': DIR_UNET / 'resnet_gray_dual_rgb' / 'bottleneck_features.npz',
}
METRICAS_SEGMENTACION = {k: v.parent / 'metricas_prueba.json' for k, v in CUELLOS.items()}

# ---------------------------------------------------------------------------- semillas y particiones
SEMILLA = 42
K_FOLDS = 5
N_REPETICIONES = 2 if PRUEBA else 5          # validación cruzada repetida 5 x 5 (P5 del director)
FOLDS_BASE_CSV = RAIZ / 'resultados' / '03_clasificacion' / 'exportados' / 'folds_sujetos.csv'
N_VAL_UNET = 8                               # sujetos de validación interna de la U-Net (4 H + 4 P)

# ---------------------------------------------------------------------------- preprocesamiento (igual que 01)
TARGET_SIZE = (224, 224)
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)
MEDIANA_PREPROC = 3
AUG_ROTACIONES = [15, 30, -15, -30]
AUG_BRILLO = (1.20, 0.80)
AUG_MEDIANAS = [3, 5]

# ---------------------------------------------------------------------------- BoVW (obs. 1)
BOVW_K = [10, 50] if PRUEBA else [10, 50, 100, 150, 200, 300]   # 10, 50, 100: Monroy; 150: probado antes; 200 y 300: ampliación (SIFT quedó en el borde)
BOVW_PUNTOS = [100, 250] if PRUEBA else [250, 500, 1000, 1500, 2000]   # máximo de puntos clave por imagen (1500 y 2000: ampliación)
BOVW_LOTE_KMEANS = 4096
BOVW_MAX_DESCRIPTORES_KMEANS = 200_000      # submuestra aleatoria para ajustar k-means (memoria)

# ---------------------------------------------------------------------------- descriptores (igual que 02a)
PCA_UMBRAL = 99            # dimensión a partir de la cual se aplica PCA
PCA_COMPONENTES = 200
DESCRIPTORES_FIJOS = {     # nombre -> archivo (sin extensión; se lee .parquet si existe, si no .csv)
    'HOG 4x4': 'hog_4x4_features',
    'HOG 8x8': 'hog_8x8_features',
    'HOG 16x16': 'hog_16x16_features',
    'Sobel-Hist Global': 'sobel_hist_1x1_features',
    'Sobel-Hist 4x4': 'sobel_hist_4x4_features',
}
DESCRIPTORES_BOVW = ['SIFT-BoVW', 'ORB-BoVW']
FUSIONES = [
    ['ORB-BoVW', 'HOG 4x4'], ['ORB-BoVW', 'HOG 8x8'], ['ORB-BoVW', 'HOG 16x16'],
    ['SIFT-BoVW', 'HOG 4x4'], ['SIFT-BoVW', 'HOG 8x8'], ['SIFT-BoVW', 'HOG 16x16'],
    ['SIFT-BoVW', 'Sobel-Hist Global'], ['SIFT-BoVW', 'Sobel-Hist 4x4'],
    ['ORB-BoVW', 'Sobel-Hist Global'], ['ORB-BoVW', 'Sobel-Hist 4x4'],
    ['HOG 4x4', 'Sobel-Hist Global'], ['HOG 8x8', 'Sobel-Hist Global'], ['HOG 16x16', 'Sobel-Hist Global'],
    ['HOG 4x4', 'Sobel-Hist 4x4'], ['HOG 8x8', 'Sobel-Hist 4x4'], ['HOG 16x16', 'Sobel-Hist 4x4'],
]
N_DESCRIPTORES_SELECCION = 3

# ---------------------------------------------------------------------------- clínicas
COLUMNAS_CLINICAS = ['GENDER_ENC', 'HAND_ENC', 'AGE']

# ---------------------------------------------------------------------------- clasificadores
CLASIFICADORES = ['RF', 'LDA', 'QDA', 'XGB']
# Configuración inicial (tabla 3.4 de la tesis; igual que 02a/03a)
CONFIG_INICIAL = {
    'RF': dict(n_estimators=100, max_depth=8, min_samples_leaf=4, min_samples_split=5,
               max_features='sqrt', class_weight='balanced'),
    'LDA': dict(solver='svd', tol=1e-4),
    'QDA': dict(reg_param=0.1),
    'XGB': dict(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=3, gamma=0.1, reg_lambda=1.0, reg_alpha=0.0, eval_metric='logloss'),
}
# Ajuste de hiperparámetros (obs. 9): criterio MCC y mallas ampliadas hacia valores más restrictivos
CRITERIO_AJUSTE = 'MCC'
MALLAS = {
    'RF': {'n_estimators': [200, 300, 500], 'max_depth': [3, 4, 6, 8, 12, None], 'min_samples_leaf': [1, 4, 8]},
    # Ampliación 2026-12-09 (probabilidades saturadas y valores en el borde en la primera corrida):
    # LDA: contracción fija además de la automática (Ledoit-Wolf); 'svd' se quita porque equivale a lsqr sin contracción
    'LDA': {'solver': ['lsqr'], 'shrinkage': [None, 'auto', 0.01, 0.1, 0.3, 0.5, 0.7, 0.9]},
    # QDA: más valores junto a 0 (0,05 se elegía al lado de 0, no ajustable) y por encima de 0,9
    # 0.0 (sin regularización) se quitó el 2026-12-10: la covarianza de la clase 0 es singular y no se pudo
    # ajustar en ninguno de los 12 vectores, ni en la primera corrida ni en el reajuste (motor.py la marcó NaN,
    # así que nunca fue elegible; quitarla no cambia ningún resultado). Ver resultados_v2/decisiones_reajuste.md
    'QDA': {'reg_param': [0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]},
    # XGB: tasa de aprendizaje, profundidad y árboles por debajo de los mínimos elegidos (0,005; 2; 200)
    'XGB': {'n_estimators': [100, 200, 300, 500], 'max_depth': [1, 2, 3, 4, 6],
            'learning_rate': [0.001, 0.0025, 0.005, 0.01, 0.05, 0.1]},
}
if PRUEBA:
    MALLAS = {'RF': {'n_estimators': [50], 'max_depth': [3, None], 'min_samples_leaf': [1]},
              'LDA': {'solver': ['lsqr'], 'shrinkage': [None, 'auto', 0.5]},
              'QDA': {'reg_param': [0.1, 0.9]},
              'XGB': {'n_estimators': [50], 'max_depth': [2], 'learning_rate': [0.1]}}
N_JOBS = int(os.environ.get('REVISION_N_JOBS', '4'))   # procesos en paralelo (16 GB de RAM: 4 es seguro)

# ---------------------------------------------------------------------------- métricas y selección
METRICAS = ['Sensibilidad', 'Especificidad', 'Balanced Accuracy', 'F1', 'MCC', 'AUC-ROC']
METRICAS_RANK_SUM = ['F1', 'MCC']
METRICA_BLOQUES = 'MCC'            # medida de los bloques de Friedman/Wilcoxon (P5)
ALFA = 0.05

# ---------------------------------------------------------------------------- evaluación final
N_BOOTSTRAP = 200 if PRUEBA else 1000
UMBRAL_DEFECTO = 0.5

# ---------------------------------------------------------------------------- interpretabilidad
PERM_REPETICIONES = 3 if PRUEBA else 20
SHAP_MUESTRA = 10 if PRUEBA else 100
SHAP_FONDO = 10 if PRUEBA else 50
LIME_PERTURBACIONES = 200 if PRUEBA else 2000
ICE_PUNTOS = 15

# ---------------------------------------------------------------------------- control de la edad (P2)
EDAD_MINIMA_SUBCONJUNTO = 38
