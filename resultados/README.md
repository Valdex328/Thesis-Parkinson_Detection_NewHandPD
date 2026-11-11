# Resultados

Solo los resultados necesarios para escribir y sustentar la tesis, organizados por objetivo. Los CSV están **sin redondear** (formato estándar de pandas). Lo obsoleto o no usado está en [`../archivo/`](../archivo/README.md).

| Carpeta | Contenido | Generado por |
|---|---|---|
| [`02_descriptores/`](02_descriptores) | Medias por fold de los 23 descriptores × 4 clasificadores (`cv_descriptores.csv`, `eval_desc_otsu.txt`, `eval_desc_hsv.txt`), Rank Sum impreso de la tesis (6 métricas), figura del Rank Sum, mapa de calor y diagrama de cajas de la validación cruzada. | `notebooks/02a_descriptores_cv`, `02b_descriptores_rank_sum` |
| [`02_unet/`](02_unet) | Medias por fold de las 4 variantes de U-Net (`Comparación Unet.xlsx`, `cv_unet.csv`), figura del Rank Sum y `figuras_cv/` (curvas y resúmenes por variante: `otsu_efficientnet`, `otsu_resnet`, `hsv_efficientnet`, `hsv_resnet`). | `notebooks/02f_…colab`, `02g_unet_rank_sum` |
| [`02_clinicas/`](02_clinicas) | Características clínicas (edad, género, mano dominante) de espiral y meandro y su análisis exploratorio. | `notebooks/02c_caracteristicas_clinicas` |
| [`03_clasificacion/`](03_clasificacion) | `cv_resultados_completos.csv` (sin *fine tuning*), `fine_tuning_resultados.csv` (mejores hiperparámetros y métricas), matrices de confusión de prueba de los 3 mejores vectores (umbral 0,5) y `exportados/`. | `notebooks/03a_clasificadores_multimodal`, `03b_evaluacion_manual_vectores` |
| [`03_clasificacion/exportados/`](03_clasificacion/exportados) | Base del análisis estadístico: `cv_por_fold.csv` (6 métricas por fold, con validación `originales` y `todas`), `prediccion_test.csv` (probabilidad y clase por imagen de prueba), `folds_sujetos.csv`, `best_params_usados.csv`, `verificacion_reproduccion.csv` y `manifest.json` (versiones y *hashes*). | `scripts/exportar_resultados_multimodal.py` |
| [`04_pruebas_estadisticas/`](04_pruebas_estadisticas) | Rank Sum de vectores y clasificadores (F1 + MCC) en CV y en prueba, consistencia CV–prueba (Spearman), brecha CV–prueba, Friedman con Iman-Davenport, Wilcoxon-Holm y W de Kendall, regla de desempate y combinación final (`seccion3_*`, `seccion4_*`, `seccion5_*`). | `notebooks/04a_pruebas_estadisticas` (Secciones 1–5) |
| [`04_evaluacion_final/`](04_evaluacion_final) | Vector final (HOG 16x16) con los 4 clasificadores, con y sin *fine tuning*: curvas ROC, AUC con IC 95 % (*bootstrap* por sujeto, 1 000 repeticiones), umbral de Youden estimado en CV y métricas en prueba con ese umbral frente al 0,5. | `notebooks/04a_pruebas_estadisticas` (Sección 6) |
| [`04_interpretabilidad/`](04_interpretabilidad) | Interpretabilidad del vector final: permutación por bloque, SHAP con signo (por imagen, por bloque y por dimensión), LIME de bloques (12 casos y 160 imágenes), ICE/PDP y los parámetros usados (imágenes y fondo). | `notebooks/04b_interpretabilidad_hog16x16`, `scripts/figuras_importancia_bloques.py` |
| [`extra_top3/`](extra_top3) | Análisis complementario de los otros dos vectores del top 3 (HOG 8x8 y SIFT+Sobel): ROC, AUC con IC, Youden y diferencias pareadas frente al vector final; `interpretabilidad/` con las mismas técnicas. No se usa para seleccionar. | `notebooks/04a_pruebas_estadisticas` (Sección 7), `notebooks/extra/` |

## Convenciones

- **Nombre de vector:** `vector_descseg-otsu_<segmentación del bottleneck>_<backbone>_<descriptor>` (por ejemplo `vector_descseg-otsu_hsv_efficientnet_HOG16x16`).
- **Configuración:** `sin_tuning` / `con_tuning`. **Validación:** `originales` (solo imágenes originales del fold) / `todas` (con aumentadas).
- **Rank Sum:** menor es mejor; los empates comparten posición.
- Las figuras de importancia por bloque (permutación y SHAP) muestran siempre las filas en el mismo orden, de arriba hacia abajo: clínico, descriptor, bottleneck.

## Notas de procedencia

- `02_descriptores/cv_descriptores.csv`, `02_unet/cv_unet.csv` y `03_clasificacion/test_evaluacion_manual_umbral_05.csv` se extrajeron de salidas impresas de notebooks (3–4 decimales), por lo que pueden mostrar empates que no existen con la precisión completa.
- `cv_descriptores.csv` y `eval_desc_otsu.txt` provienen de dos corridas distintas de los descriptores; el Rank Sum impreso en la tesis sale de `eval_desc_otsu.txt`.
- Los resultados de `03_clasificacion/` provienen de la ejecución original (julio de 2026); `scripts/exportar_resultados_multimodal.py` los reproduce con una diferencia máxima de 0,006 en cualquier métrica por combinación.
