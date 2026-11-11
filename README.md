# Detección automática de la enfermedad de Parkinson a partir de trazados manuales

Trabajo de grado: sistema que clasifica a una persona como **sana** o **con enfermedad de Parkinson (EP)** a partir de imágenes de espirales y meandros dibujados a mano (dataset **NewHandPD with Signals**, Universidade Estadual de Londrina), combinando visión artificial clásica, una U-Net como extractor de características y clasificadores de *shallow learning*.

El repositorio contiene el código, los notebooks, los resultados necesarios para la tesis y la documentación metodológica. **No incluye los datos** (imágenes, descriptores ni vectores, ~16 GB); ver [Reproducibilidad](#reproducibilidad).

---

## Resumen del sistema

```
imágenes (espiral / meandro)
   │  CLAHE · redimensión 224×224 · segmentación (Otsu o HSV) · data augmentation (solo entrenamiento)
   ▼
┌───────────────────────┬──────────────────────────────┬─────────────────────────┐
│ Descriptor clásico    │ Bottleneck de una U-Net      │ Características clínicas │
│ HOG 16x16 / 8x8 /     │ (EfficientNet-B1 o ResNet-18 │ edad, género, mano       │
│ SIFT-BoVW + Sobel     │  con ASPP + CBAM)            │ dominante                │
│ (HOG: PCA a 200 comp.)│                              │                          │
└───────────┬───────────┴──────────────┬───────────────┴────────────┬────────────┘
            └──────────────── vector multimodal (459 columnas con HOG) ─────────┘
                                         │
              RF · LDA · QDA · XGBoost  (StratifiedGroupKFold K=5 por sujeto, GridSearchCV)
                                         │
              Rank Sum (F1 + MCC) · Friedman · Wilcoxon-Holm · evaluación en el conjunto de prueba
                                         │
              Interpretabilidad por bloque: permutación · SHAP · LIME · ICE/PDP
```

**Protocolo.** División por sujeto: 66 personas (31 con EP y 35 sanas); **46 para entrenamiento** (4 048 imágenes: 368 originales + 3 680 aumentadas) y **20 para prueba** (160 imágenes originales: 72 de EP y 88 de sanos). La validación cruzada (K = 5, semilla 42) agrupa por sujeto, por lo que no hay fuga entre imágenes aumentadas y sus originales. El conjunto de prueba **no se usa para seleccionar**, solo para comparar y verificar. Las decisiones metodológicas están en [`docs/decisiones_metodologicas.md`](docs/decisiones_metodologicas.md).

## Resultados principales

Detalle completo y archivos en [`resultados/`](resultados/README.md).

| Etapa | Resultado |
|---|---|
| Descriptores (23 candidatos, Rank Sum F1+MCC) | HOG 16x16 (15) < SIFT-BoVW + Sobel-Hist Global (16) < HOG 8x8 (33,5). Sin ganador significativo. |
| U-Net (4 variantes) | **EfficientNet + HSV** (Rank Sum 8; el rango posible es 8–32); ganador significativo (Wilcoxon-Holm p = 0,023). |
| Vector multimodal con *fine tuning* (12 candidatos) | **EfficientNet + HSV + HOG 16x16** (Rank Sum 20), seguido de HOG 8x8 (23) y SIFT+Sobel (27). Las diferencias no son significativas; se resolvió con la regla de desempate (menor Rank Sum). |
| Clasificador | **LDA** con *fine tuning* (ganador significativo en CV); sin *fine tuning*, RF por Rank Sum (sin ganador significativo). |

**Sistema final** (EfficientNet + HSV + HOG 16x16, LDA con *fine tuning*):

| | AUC-ROC | F1 | MCC | Sensibilidad | Especificidad |
|---|---|---|---|---|---|
| Validación cruzada (46 sujetos) | 0,966 | 0,892 | 0,808 | 0,880 | 0,924 |
| Prueba (20 sujetos, umbral 0,5) | 0,883 [IC 95 %: 0,738; 0,985] | 0,810 | 0,636 | 0,944 | 0,682 |

![Curvas ROC en prueba](resultados/04_evaluacion_final/roc_vector_final.png)

**Limitaciones que conviene tener presentes** (se discuten en los notebooks):
- El rendimiento en prueba es menor que en validación cruzada (AUC medio 0,81 frente a 0,95), principalmente por la especificidad.
- La selección del vector **no se confirma** con el conjunto de prueba (correlación de Spearman entre el Rank Sum en CV y en prueba no significativa); el conjunto de prueba es pequeño (20 sujetos, 160 imágenes no independientes) y los intervalos son anchos.
- Con 8 bloques (4 clasificadores × 2 métricas) la prueba de Wilcoxon no puede alcanzar significancia frente a 11 rivales (p mínimo ajustado de Holm: 0,086).
- El *fine tuning* usa `GridSearchCV` sin validación cruzada anidada.
- Los modelos entrenados (PCA, escalador y clasificador) no se guardan en el repositorio.

## Estructura del repositorio

```
.
├── notebooks/                  Pipeline completo, numerado en el orden de ejecución
│   ├── 01_preprocesamiento.ipynb
│   ├── 02a_descriptores_cv.ipynb · 02b_descriptores_rank_sum.ipynb · 02c_caracteristicas_clinicas.ipynb
│   ├── 02d_unet_efficientnet_colab.ipynb · 02e_unet_resnet_colab.ipynb · 02f_clasificadores_bottleneck_colab.ipynb
│   ├── 02g_unet_rank_sum.ipynb · 02h_vectores_multimodales.ipynb
│   ├── 03a_clasificadores_multimodal.ipynb · 03b_evaluacion_manual_vectores.ipynb
│   ├── 04a_pruebas_estadisticas.ipynb · 04b_interpretabilidad_hog16x16.ipynb
│   └── extra/                  Interpretabilidad de los otros dos vectores del top 3 (HOG 8x8, SIFT+Sobel)
├── scripts/
│   ├── exportar_resultados_multimodal.py     Métricas por fold y predicciones de prueba (12 vectores × 4 clasificadores)
│   └── figuras_importancia_bloques.py        Figuras de importancia por bloque con orden fijo de filas
├── resultados/                 Solo lo necesario para la tesis (ver resultados/README.md)
├── docs/                       Objetivos y decisiones metodológicas
├── archivo/                    Resultados y notebooks obsoletos o no usados (conservados por trazabilidad)
└── requirements.txt
```

## Reproducibilidad

1. **Datos (no incluidos).** Descargar *NewHandPD with Signals* y colocar en la raíz del proyecto `Spiral/`, `Meander/` (con `NewSpiral_fixed.csv` y `NewMeander_fixed.csv`), `Circle/` y `TempSignals/`.
2. **Entorno.** Python 3.12 y `pip install -r requirements.txt`. Los notebooks `02d`, `02e` y `02f` se ejecutan en Google Colab (U-Net con PyTorch).
3. **Orden de ejecución** (los notebooks localizan la raíz del repositorio por sí mismos, se pueden abrir desde la raíz o desde `notebooks/`):

   | Paso | Notebook | Produce |
   |---|---|---|
   | 1 | `01_preprocesamiento` (ejecutar con `MASK_MODE='single'` y con `'dual_rgb'`) | imágenes procesadas, `train/test_images.npz` y descriptores en `tesis_gray_single/` (Otsu) y `tesis_gray_dual_rgb/` (HSV) |
   | 2 | `02a`, `02b`, `02c` | selección de descriptores (Rank Sum) y características clínicas en `tesis_features/` |
   | 3 | `02d`, `02e` (Colab), `02f`, `02g` | bottlenecks de la U-Net (`bottleneck_*.npz`) y Rank Sum de las 4 variantes |
   | 4 | `02h_vectores_multimodales` | `vectores_multimodales/*.npz` |
   | 5 | `03a_clasificadores_multimodal` | CV, *fine tuning* (3–4 h) → `resultados/03_clasificacion/` |
   | 6 | `python scripts/exportar_resultados_multimodal.py` | `resultados/03_clasificacion/exportados/` (reanuda desde `_parciales/` si se interrumpe) |
   | 7 | `04a_pruebas_estadisticas` | Rank Sum, Friedman, Wilcoxon-Holm, consistencia CV–prueba, ROC, Youden, AUC con IC |
   | 8 | `04b_interpretabilidad_hog16x16` | permutación, SHAP, LIME, ICE/PDP del vector final |

   Los pasos 5 y 8 son los más lentos; `04a` se ejecuta en minutos a partir de los CSV exportados.
4. **Semillas.** 42 en divisiones, modelos, SHAP, LIME y bootstrap.

> Los archivos `.npz`, los descriptores (130 MB – 3,6 GB cada uno) y las imágenes están excluidos por tamaño (`.gitignore`). Los resultados ya calculados sí están en `resultados/`, de modo que el análisis estadístico y las figuras se pueden revisar sin repetir el pipeline.

## Documentación

- [`docs/Project_context.md`](docs/Project_context.md): objetivos de la tesis.
- [`docs/decisiones_metodologicas.md`](docs/decisiones_metodologicas.md): protocolo, criterios de selección y de desempate, y transparencia sobre qué se vio antes de fijar cada criterio.
- [`resultados/README.md`](resultados/README.md): dónde está cada resultado y qué notebook lo produce.
- [`archivo/README.md`](archivo/README.md): qué se archivó y por qué.

## Autor

Daniel Valderrama: trabajo de grado.
