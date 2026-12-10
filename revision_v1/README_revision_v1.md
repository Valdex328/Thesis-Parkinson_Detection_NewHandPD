# Revisión V1: re-ejecución de experimentos (observaciones del director, 7 de diciembre de 2026)

Esta carpeta rehace los experimentos para que **ninguna decisión use el conjunto de prueba** y para
agregar los análisis que pidió el director. Los notebooks de la V1 (`notebooks/01`–`04`) no se tocan.

| Obs. | Qué corrige | Dónde |
|---|---|---|
| 1 | Vocabulario BoVW y sus parámetros elegidos con CV, ajustados dentro de cada fold | R01, R02, R03 |
| 2, 11 | U-Net: tasa de aprendizaje y punto de control con validación interna (8 sujetos) | R04 (Colab), R05 |
| 4 | Validación solo con imágenes originales en todas las etapas | `motor.py` (todas) |
| 9 | Ajuste con criterio MCC y mallas ampliadas | `config.py`, R06 |
| 13 | PCA, escalador y BoVW ajustados dentro de cada fold | `comun.Bloques` |
| 7, 8 | Validación cruzada repetida 5 × 5, bloques = particiones, MCC; p mínimo | R06, R07 |
| 10 | Umbral de Youden con predicciones fuera de fold; calibración (Brier) | R08 |
| 5 | Desempeño por sujeto (Clopper-Pearson) e IC por bootstrap de todas las métricas | R08 |
| 3, 14 | Piso de la edad, ablación por grupos, Ridge de la edad, subconjunto ≥ 38 años | R09 |
| 6 | Particiones y folds congelados y publicados | R00 |
| 12 | Tabla de correcciones de los CSV clínicos | R11 |

## Antes de empezar (equipo del laboratorio)

```
git fetch
git checkout revision-v1
git pull
```

Deben estar en la raíz del repositorio, como en la V1: `Spiral/`, `Meander/` (imágenes y CSV),
`tesis_gray_dual_rgb/` (o `tesis_gray_single/`) con los descriptores en `.parquet`,
`tesis_features/` con `clinical_features_{spiral,meander}.csv`.
Los CSV **originales** de NewHandPD (sin corregir): si no se llaman `Spiral/NewSpiral.csv` y
`Meander/NewMeander.csv`, ajustar `CSV_CLINICOS_ORIGINALES` en `revision_v1/config.py`.

Se ejecuta todo **desde la raíz del repositorio y en una terminal** (más estable que el modo
interactivo para corridas largas):

```
python revision_v1/R00_particiones.py
```

Paralelismo: 4 procesos por defecto. Si la RAM (16 GB) se llena, bajar con
`set REVISION_N_JOBS=2` (cmd) o `$env:REVISION_N_JOBS=2` (PowerShell) antes de ejecutar.

## Orden de ejecución

Las ramas A (Colab) y B (local) corren **en paralelo**. B4 necesita que A haya terminado.

| Paso | Dónde | Comando / acción | Tiempo aprox. | Produce |
|---|---|---|---|---|
| **B0** | Local | `python revision_v1/R00_particiones.py` | segundos | `resultados_v2/00_particiones/` (imprime los 8 sujetos de validación de la U-Net) |
| **A1** | Colab | `notebooks/R04_unet_efficientnet_colab.ipynb` con `MASCARA='gray_dual_rgb'`, `LR_CANDIDATAS=[1e-3, 3e-4, 1e-4]` | 3 entrenamientos | tasa elegida para EfficientNet-B1 |
| **A2** | Colab | `notebooks/R04_unet_resnet_colab.ipynb`, igual que A1 (en otra sesión o cuenta, en paralelo) | 3 entrenamientos | tasa elegida para ResNet-18 |
| **A3** | Colab | Cada notebook con `MASCARA='gray_single'` y `LR_CANDIDATAS=[tasa elegida en A1/A2]` | 1 entrenamiento cada uno | — |
| **B1** | Local | `python revision_v1/R01_bovw_descriptores_locales.py` | 15–40 min | `revision_v1_datos/bovw/` |
| **B2** | Local | `python revision_v1/R02_bovw_malla.py` | 1,5–3 h (malla ampliada: 6 vocabularios × 5 máximos de puntos) | `resultados_v2/01_bovw/` |
| **B3** | Local | `python revision_v1/R03_descriptores_seleccion.py` | 1–2 h | `resultados_v2/02_descriptores/` (3 descriptores) |
| **B4** | Local | Copiar de Drive (ver abajo) y `python revision_v1/R05_unet_seleccion.py` | 5–10 min | `resultados_v2/03_unet/` |
| **B5** | Local | `python revision_v1/R06_vectores_ajuste_cv.py` (reanudable) | 2–4 h | `resultados_v2/04_vectores/` |
| **B6** | Local | `python revision_v1/R07_pruebas_estadisticas.py` | segundos | `resultados_v2/05_pruebas/` |
| **B7** | Local | `python revision_v1/R08_evaluacion_final.py` | 1–3 min | `resultados_v2/06_evaluacion_final/` |
| **B8** | Local | `python revision_v1/R09_control_edad.py` | 20–40 min | `resultados_v2/07_control_edad/` |
| **B9** | Local | `python revision_v1/R10_interpretabilidad.py` | 30–90 min | `resultados_v2/08_interpretabilidad/` |
| **B10** | Local | `python revision_v1/R11_csv_clinicos.py` | segundos | `resultados_v2/09_csv_clinicos/` (puede correr en cualquier momento) |

### Colab (A1–A3)

1. Abrir el notebook desde GitHub (rama `revision-v1`) o subirlo. Entorno con GPU T4.
2. En la celda **«REVISIÓN V1 — CONFIGURAR AQUÍ»** pegar el enlace de la carpeta de Drive con los
   `.npz` de la máscara HSV (`GDRIVE_URLS['gray_dual_rgb']`); la de Otsu ya está.
3. Comprobar que la lista de sujetos de validación que imprime la celda de *DataLoader* coincide con
   la que imprimió `R00_particiones.py`. Si no coincide, pegar la de R00 en `VAL_SUJETOS_MANUAL`.
4. Ejecutar todo. Cada tasa queda guardada en Drive
   (`MyDrive/Tesis_Parkinson/revision_v1/unet_<backbone>_<mascara>/`); si Colab se desconecta,
   al volver a ejecutar se salta lo que ya terminó.
5. Tasa elegida: en `seleccion_lr.json` (menor pérdida de la validación interna).

### Copiar los cuellos de botella al equipo local (antes de B4)

De cada carpeta de Drive `unet_<backbone>_<mascara>/`, copiar `bottleneck_features.npz`,
`metricas_prueba.json` y `seleccion_lr.json` a:

| Drive | Local |
|---|---|
| `unet_efficientnet_gray_single/` | `revision_v1_datos/unet/efficientnet_gray_single/` |
| `unet_resnet_gray_single/` | `revision_v1_datos/unet/resnet_gray_single/` |
| `unet_efficientnet_gray_dual_rgb/` | `revision_v1_datos/unet/efficientnet_gray_dual_rgb/` |
| `unet_resnet_gray_dual_rgb/` | `revision_v1_datos/unet/resnet_gray_dual_rgb/` |

## Qué guardar y traer para la redacción

Toda la carpeta `resultados_v2/` (CSV y JSON pequeños; se versiona con `git add resultados_v2` y
`git push`). `revision_v1_datos/` es pesada y no se versiona.

## Si algo falla

- **R01 se detiene en la verificación del HOG:** el preprocesamiento replicado no coincide con el
  de la V1; revisar que las imágenes sean las mismas y los parámetros de `config.py`.
- **Memoria llena en R03:** bajar `REVISION_N_JOBS` a 2 (los candidatos con HOG 4x4 ya corren en serie).
- **R06 se interrumpe:** volver a ejecutarlo; salta los vectores ya terminados (`_por_vector/`).
- **Prueba rápida del flujo completo con datos sintéticos** (no toca los datos reales):
  `python revision_v1/prueba_sintetica.py <carpeta_temporal>` (≈ 10 min).

## Reajuste con mallas ampliadas (9 de diciembre)

Tras la primera corrida, LDA y QDA tienen probabilidades saturadas (umbral de Youden inestable) y XGB quedó
en el mínimo de su malla. Se amplían las mallas de LDA (contracción fija 0,01-0,9 además de `auto`), QDA
(0,01; 0,02; 0,95; 0,99) y XGB (100 árboles, profundidad 1, tasas 0,001 y 0,0025). RF no cambia y se conserva.

```
git pull
$env:REVISION_REAJUSTAR="LDA,QDA,XGB"
python revision_v1/R06_vectores_ajuste_cv.py
Remove-Item Env:REVISION_REAJUSTAR
python revision_v1/R07_pruebas_estadisticas.py
python revision_v1/R08_evaluacion_final.py
python revision_v1/R09_control_edad.py
python revision_v1/R10_interpretabilidad.py
git add resultados_v2; git commit -m "Resultados del reajuste LDA, QDA y XGB"; git push
```

R06 en modo reajuste se puede reanudar (marca `_reajuste_LDA_QDA_XGB.ok` por vector).
