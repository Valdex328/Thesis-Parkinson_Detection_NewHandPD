# Archivo

Material que **ya no se usa** en la tesis pero se conserva por trazabilidad. Nada de esta carpeta es entrada de los notebooks vigentes, salvo la excepción indicada.

## `notebooks/`

| Archivo | Por qué se archivó |
|---|---|
| `pruebas_estadisticas_objetivo4_6metricas.ipynb` | Versión inicial del análisis estadístico: usaba las 6 métricas y solo los candidatos finalistas leídos de las tablas `.tex` de la tesis. Reemplazado por `notebooks/04a_pruebas_estadisticas.ipynb` (F1 + MCC, datos por fold). |
| `interpretabilidad_modelo_final_hog8x8_version_inicial.ipynb` | Primera corrida de interpretabilidad (solo HOG 8x8, sin exportar los SHAP con signo). Reemplazado por `notebooks/04b_interpretabilidad_hog16x16.ipynb` y `notebooks/extra/`. |

Las rutas dentro de estos notebooks son las anteriores a la reorganización; no se pueden ejecutar tal cual.

## `obsoletos/`

| Carpeta | Contenido |
|---|---|
| `02_unet_version_antigua/` | `Comparación Unet.xlsx/.parquet` y `rank_sum_comparativo_unet.png` de junio de 2026: **valores distintos** de los vigentes (por ejemplo, EfficientNet + Otsu con RF tenía F1 0,917 frente a 0,839 vigente). La versión vigente está en `resultados/02_unet/`. |
| `03_clasificacion_6metricas/` | Rank Sum de vectores y clasificadores con las 6 métricas (antes y después del *fine tuning*), `evaluacion_final_test.csv` (seleccionado por sensibilidad) y `evaluacion_manual_cv/test.csv`. Reemplazados por el Rank Sum con F1 + MCC. **Excepción:** `notebooks/04a_pruebas_estadisticas.ipynb` lee los `rank_sum_*.csv` de aquí como valores previos para comparar. |
| `04_pruebas_6metricas/` | Resultados del análisis estadístico inicial (6 métricas, solo finalistas) y su variante descartada con los 23 descriptores y los 12 vectores (`_descartado_12_vectores/`). |
| `04_interp_hog8x8_inicial/` | Figuras y LIME de HOG 8x8 solo con LDA (versión anterior a la comparación de los 4 clasificadores). |
| `04_interp_hog8x8_respaldo/` | Respaldo de la interpretabilidad de HOG 8x8 antes de re-ejecutarla (incluye las figuras con las filas ordenadas por importancia y el resumen de 4 filas). |

## `no_usados/`

| Carpeta | Contenido |
|---|---|
| `03_rechazo_y_tsne/` | Opción de rechazo (curvas riesgo–cobertura, matrices de confusión con umbral τ) y proyecciones t-SNE de los 3 mejores vectores. El notebook `03b_evaluacion_manual_vectores` los genera, pero **la tesis no usa** ni la opción de rechazo ni t-SNE. |
