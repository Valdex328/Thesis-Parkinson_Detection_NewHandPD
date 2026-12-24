# Detección automática de la enfermedad de Parkinson a partir de trazados manuales

Trabajo de grado: sistema que clasifica a una persona como **sana** o **con enfermedad de Parkinson (EP)** a partir de imágenes de espirales y meandros dibujados a mano (dataset **NewHandPD with Signals**, Universidade Estadual Paulista (UNESP)), combinando visión artificial clásica, una U-Net como extractor de características y clasificadores de *shallow learning*.

El repositorio contiene el código del pipeline completo, los notebooks y los resultados que usa la tesis. **No incluye los datos** (imágenes, descriptores ni cuellos de botella, varios GB); ver [Datos y entorno](#datos-y-entorno).

---

## Resumen del sistema

```
imágenes (espiral / meandro)
   │  CLAHE · redimensión 224×224 · segmentación (Otsu o HSV) · aumento de datos (solo entrenamiento)
   ▼
┌───────────────────────┬──────────────────────────────┬─────────────────────────┐
│ Descriptor clásico    │ Cuello de botella de una     │ Características clínicas │
│ HOG 4x4 / 8x8 / 16x16 │ U-Net (EfficientNet-B1 o     │ edad, género, mano       │
│ Sobel-Hist · SIFT/ORB │ ResNet-18, con ASPP + CBAM)  │ dominante                │
│ con BoVW · fusiones   │ 256 dimensiones              │                          │
└───────────┬───────────┴──────────────┬───────────────┴────────────┬────────────┘
            └──────────────── vector multimodal (12 candidatos) ───┘
                                         │
              RF · LDA · QDA · XGBoost  (validación cruzada por sujeto, búsqueda en malla, criterio MCC)
                                         │
              Rank Sum (F1 + MCC) · Friedman · Wilcoxon-Holm · evaluación en el conjunto de prueba
                                         │
              Interpretabilidad por grupo: permutación · Shapley por grupos · LIME · ICE/PDP
```

**Protocolo.** División por sujeto: 66 personas (31 con EP y 35 sanas); **46 para entrenamiento** (4 048 imágenes: 368 originales y 3 680 aumentadas) y **20 para prueba** (160 imágenes originales). El conjunto de prueba **no interviene en ninguna decisión**: ni en el ajuste de hiperparámetros, ni en la elección del descriptor, de la U-Net, del vector, del clasificador o del umbral; solo se usa para evaluar y para verificar. Reglas que lo garantizan:

- Toda transformación que se ajusta con datos (vocabulario BoVW, PCA, escalador) se ajusta **dentro de cada fold**, solo con el entrenamiento de ese fold.
- En cada fold se entrena con originales y aumentadas de los sujetos de entrenamiento y se valida **solo con las imágenes originales** de los sujetos de validación. La división es por sujeto, de modo que no hay fuga entre una imagen aumentada y su original.
- La U-Net se entrena con 38 sujetos y se valida internamente con 8 (4 sanos y 4 con EP); su tasa de aprendizaje y su punto de control se eligen con esa validación.
- Validación cruzada de 5 folds repetida 5 veces (25 particiones; la repetición 0 usa los folds base y las demás, semilla 42 + r), con los sujetos de cada fold congelados en `resultados/00_particiones/particiones.csv`.
- El criterio de ajuste de hiperparámetros es el MCC y el umbral de Youden se estima con predicciones fuera de fold.

## Resultados principales

Detalle completo en [`resultados/`](resultados) (CSV y JSON sin redondear).

| Etapa | Resultado |
|---|---|
| BoVW (script 02) | SIFT: k = 150 y 1 000 puntos clave; ORB: k = 50 y 250 puntos clave (elegidos con validación cruzada). |
| Descriptores (23 candidatos, Rank Sum F1 + MCC) | HOG 16x16 (30), SIFT-BoVW + HOG 8x8 (51) y HOG 8x8 (53) pasan a los vectores multimodales. |
| U-Net (4 variantes) | **ResNet-18 + Otsu** (Rank Sum 11), seguida de EfficientNet + HSV (16), ResNet + HSV (23) y EfficientNet + Otsu (30). |
| Vector multimodal (12 candidatos) | **`otsu_resnet + HOG 8x8`**: empata en el primer puesto (Rank Sum 29) con `otsu_resnet + SIFT-BoVW + HOG 8x8`; se desempata por estabilidad (ver [`resultados/decisiones.md`](resultados/decisiones.md)). Las diferencias no son significativas. |
| Clasificador | **LDA** (Rank Sum 34; RF 56, XGB 67, QDA 83). Friedman no significativo (p = 0,25). |

**Sistema final** (`otsu_resnet + HOG 8x8`, LDA), en el conjunto de prueba (20 sujetos, 160 imágenes) con umbral 0,5: sensibilidad 0,931; especificidad 0,659; F1 0,793; MCC 0,600; AUC-ROC 0,855 (IC 95 % por *bootstrap* por sujeto: 0,687 a 0,975). Por sujeto: 9 de 9 con EP y 7 de 11 sanos clasificados correctamente.

**Limitaciones que conviene tener presentes:**
- El rendimiento en prueba es menor que en validación cruzada, principalmente por la especificidad.
- La selección del vector **no se confirma** con el conjunto de prueba (correlación de Spearman entre el Rank Sum en CV y en prueba no significativa: `resultados/05_pruebas/verificacion_prueba.json`); el conjunto de prueba es pequeño y sus 160 imágenes no son independientes.
- Los modelos entrenados (PCA, escalador y clasificador) no se guardan en el repositorio.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── notebooks/                      Entradas del pipeline que no son scripts
│   ├── 01_preprocesamiento.ipynb           imágenes procesadas, máscaras, aumento de datos, HOG y Sobel-Hist
│   ├── 02_caracteristicas_clinicas.ipynb   edad, género y mano dominante por imagen
│   ├── 03_unet_efficientnet_colab.ipynb    U-Net EfficientNet-B1 (Colab, GPU)
│   └── 04_unet_resnet_colab.ipynb          U-Net ResNet-18 (Colab, GPU)
├── src/                            Código compartido
│   ├── config.py                           semillas, rutas, mallas, criterio de ajuste, repeticiones
│   ├── comun.py                            índice de imágenes, particiones, bloques por fold, BoVW, Rank Sum
│   ├── motor.py                            búsqueda en malla y validación cruzada en paralelo
│   └── vectores.py                         definición de los vectores multimodales
├── scripts/                        Pipeline numerado en el orden de ejecución
│   ├── 00_particiones.py … 20_csv_corregidos.py
│   └── prueba_sintetica.py                 prueba de punta a punta con datos sintéticos
├── resultados/                     Resultados de cada etapa (se versionan)
└── datos/                          Salidas pesadas intermedias (no se versionan)
```

La numeración de los scripts deja libre el **04**: es el entrenamiento de la U-Net, que se hace en los notebooks `03` y `04` (Google Colab) y se ejecuta entre el script 03 y el 05. Los números de los notebooks y los de los scripts son independientes.

## Datos y entorno

1. **Dataset (no incluido).** Descargar *NewHandPD with Signals* y colocar en la raíz del repositorio `Spiral/` y `Meander/` (imágenes y los CSV corregidos `NewSpiral_fixed.csv` y `NewMeander_fixed.csv`). Los CSV corregidos se generan con `python scripts/20_csv_corregidos.py` a partir de los originales de la descarga (`NewSpiral.csv` y `NewMeander.csv`) y de `resultados/09_csv_clinicos/correcciones_detalle.csv`. Para el script 11 también se necesitan los CSV **originales** (`Spiral/NewSpiral.csv` y `Meander/NewMeander.csv`); si están en otra carpeta, ajustar `CSV_CLINICOS_ORIGINALES` en `src/config.py`.
2. **Entorno.** Python 3.12 y `pip install -r requirements.txt`. Los notebooks `03` y `04` se ejecutan en Google Colab (GPU T4, PyTorch).
3. **Variables de entorno** (opcionales):

   | Variable | Efecto |
   |---|---|
   | `TESIS_RAIZ` | Carpeta raíz de los datos y de las salidas (por defecto, la del repositorio, donde está `requirements.txt`). |
   | `TESIS_N_JOBS` | Procesos en paralelo (4 por defecto; con 16 GB de RAM, bajar a 2 si la memoria se llena). |
   | `TESIS_REAJUSTAR` | Lista de clasificadores (por ejemplo `LDA,QDA,XGB`) cuya búsqueda en malla, validación cruzada 5 × 5 y prueba se repiten en el script 06 conservando los demás. |
   | `TESIS_PRUEBA` | Con `1` reduce mallas y repeticiones; lo usa `scripts/prueba_sintetica.py`. |

4. Todos los comandos se ejecutan **desde la raíz del repositorio y en una terminal** (más estable que el modo interactivo en corridas largas). En PowerShell: `$env:TESIS_N_JOBS=2`; en cmd: `set TESIS_N_JOBS=2`.

## Orden de ejecución

Los pasos 4 y 5 (Colab) corren en paralelo con los pasos 6 a 8 (local). El paso 9 necesita los cuellos de botella del paso 5.

| Paso | Dónde | Qué se ejecuta | Tiempo aprox. | Produce |
|---|---|---|---|---|
| 1 | Local | `notebooks/01_preprocesamiento.ipynb`, con `MASK_MODE='single'` (Otsu) y con `'dual_rgb'` (HSV) | horas (HOG 4x4 es lo más lento) | `tesis_gray_single/` y `tesis_gray_dual_rgb/` con las tablas HOG y Sobel-Hist (`.parquet`/`.csv`) y `processed_images/{train,test}_images.npz` |
| 2 | Local | `notebooks/02_caracteristicas_clinicas.ipynb` | segundos | `tesis_features/clinical_features_{spiral,meander}.csv` |
| 3 | Local | `python scripts/00_particiones.py` | segundos | `resultados/00_particiones/` (imprime los 8 sujetos de validación de la U-Net) |
| 4 | Colab | `notebooks/03_unet_efficientnet_colab.ipynb`, una vez con `MASCARA='gray_dual_rgb'` y otra con `'gray_single'`, siempre con `LR_CANDIDATAS=[1e-3, 3e-4, 1e-4]` | 3 entrenamientos por máscara | `bottleneck_features.npz`, `metricas_prueba.json` y `seleccion_lr.json` en Drive |
| 5 | Colab | `notebooks/04_unet_resnet_colab.ipynb`, igual (otra sesión o cuenta, en paralelo) | 3 entrenamientos por máscara | ídem |
| 6 | Local | `python scripts/01_bovw_descriptores_locales.py` | 15–40 min | `datos/bovw/` |
| 7 | Local | `python scripts/02_bovw_malla.py` | 1,5–3 h | `resultados/01_bovw/` |
| 8 | Local | `python scripts/03_descriptores_seleccion.py` | 1–2 h | `resultados/02_descriptores/` (3 descriptores) |
| 9 | Local | copiar los cuellos de botella (ver abajo) y `python scripts/05_unet_seleccion.py` | 5–10 min | `resultados/03_unet/` |
| 10 | Local | `python scripts/06_vectores_ajuste_cv.py` (reanudable) | 2–4 h | `resultados/04_vectores/` |
| 11 | Local | `python scripts/07_pruebas_estadisticas.py` | segundos | `resultados/05_pruebas/` |
| 12 | Local | `python scripts/08_evaluacion_final.py` | 1–3 min | `resultados/06_evaluacion_final/` |
| 13 | Local | `python scripts/09_control_edad.py` (reanudable; lee `resultados/09_csv_clinicos/`, que ya está versionado) | 30–60 min | `resultados/07_control_edad/` |
| 14 | Local | `python scripts/10_interpretabilidad.py` | 10–30 min | `resultados/08_interpretabilidad/` |
| 15 | Local | `python scripts/11_csv_clinicos.py` (solo si se cambian los CSV clínicos: no hace falta repetirlo antes del paso 13, sus resultados están versionados; si falta algún CSV de entrada termina con error sin escribir nada) | segundos | `resultados/09_csv_clinicos/` |
| 16 | Local | `python scripts/12_ablacion_correccion.py` (después del paso 13) | segundos | `resultados/07_control_edad/ablacion_correccion_prueba.csv` |
| 17 | Local | `python scripts/13_sesgo_cuello.py` (después del paso 13) | minutos | `resultados/10_sesgo_cuello/` |
| 18 | Local | `python scripts/14_lime_fidelidad.py` (después del paso 14) | segundos | `resultados/08_interpretabilidad/lime_casos_fidelidad.csv` |
| 19 | Colab o local | `python scripts/15_descriptores_sin_copias.py` (o `notebooks/05_descriptores_sin_copias_colab.ipynb`; reanudable) | 4–5 h | `resultados/11_sin_copias/` |
| 20 | Local | `python scripts/16_vectores_sin_copias.py` (después del paso 10; reanudable) | 2–3 h | `resultados/12_vectores_sin_copias/` |
| 21 | Local | `python scripts/17_sensibilidad_prueba.py` (después de los pasos 12 y 13) | 25 min | `resultados/13_sensibilidad_prueba/` |
| 22 | Local | `python scripts/18_unet_sin_copias.py` (después del paso 9) | 5–10 min | `resultados/14_unet_sin_copias/` |
| 23 | Local | `python scripts/19_sensibilidad_cv.py` (después de los pasos 19 y 20) | 1 min | `resultados/15_sensibilidad_cv/` |

### Colab (pasos 4 y 5)

1. Abrir el notebook desde GitHub o subirlo. Entorno con GPU T4.
2. En la celda **CONFIGURAR AQUÍ** pegar el enlace de la carpeta de Drive con `train_images.npz` y `test_images.npz` de la máscara elegida (`GDRIVE_URLS`).
3. Comprobar que la lista de sujetos de validación que imprime la celda de *DataLoader* coincide con la que imprimió `scripts/00_particiones.py`. Si no coincide, pegar la del script 00 en `VAL_SUJETOS_MANUAL`.
4. Ejecutar todo. Cada tasa queda guardada en Drive (`MyDrive/Tesis_Parkinson/unet_<backbone>_<máscara>/`); si Colab se desconecta, al volver a ejecutar se salta lo que ya terminó.
5. La tasa elegida está en `seleccion_lr.json` (menor pérdida de la validación interna).

### Cuellos de botella al equipo local (antes del script 05)

De cada carpeta de Drive `unet_<backbone>_<máscara>/`, copiar `bottleneck_features.npz`, `metricas_prueba.json` y `seleccion_lr.json` a:

| Drive | Local |
|---|---|
| `unet_efficientnet_gray_single/` | `datos/unet/efficientnet_gray_single/` |
| `unet_resnet_gray_single/` | `datos/unet/resnet_gray_single/` |
| `unet_efficientnet_gray_dual_rgb/` | `datos/unet/efficientnet_gray_dual_rgb/` |
| `unet_resnet_gray_dual_rgb/` | `datos/unet/resnet_gray_dual_rgb/` |

### Prueba de punta a punta con datos sintéticos

```
python scripts/prueba_sintetica.py <carpeta_nueva_o_vacia>
```

Crea imágenes, tablas de descriptores, CSV clínicos y cuellos de botella falsos en una carpeta nueva o vacía (no reutiliza corridas anteriores), ejecuta los scripts 00 a 11 (el 11 antes del 09) con mallas y repeticiones reducidas (≈ 10 min) y no toca los datos reales ni `resultados/`. Además de comprobar que existen las salidas, verifica cálculos: el signo de las diferencias de AUC de la ablación, los valores de Shapley frente a un modelo de valor conocido y que la sensibilidad a los datos originales revierte género, mano y edad.

## Qué hace cada script

| Script | Qué hace |
|---|---|
| `00_particiones.py` | Congela las particiones: clase, conjunto, fold de cada repetición (el 0 sale de `resultados/00_particiones/folds_base.csv`) y sujetos de validación interna de la U-Net. |
| `01_bovw_descriptores_locales.py` | Extrae los descriptores locales SIFT y ORB de cada imagen para cada máximo de puntos clave; comprueba antes que el preprocesamiento replicado coincide con el del notebook 01 (HOG 16x16). No ajusta vocabularios. Al final (también cuando los `.npz` ya existen: entonces no extrae ni verifica nada) escribe `resultados/01_bovw/puntos_por_imagen.csv`. |
| `02_bovw_malla.py` | Malla de BoVW (vocabulario 10 a 300, 250 a 2 000 puntos) con el vocabulario ajustado dentro de cada fold; elige la combinación de menor Rank Sum por descriptor. |
| `03_descriptores_seleccion.py` | 23 descriptores candidatos (individuales y fusiones) con 4 clasificadores; PCA y vocabulario dentro de cada fold; elige los 3 de menor Rank Sum. |
| `05_unet_seleccion.py` | Validación cruzada de las 4 variantes de U-Net y Rank Sum; reúne Dice e IoU en prueba. |
| `06_vectores_ajuste_cv.py` | 12 vectores multimodales: búsqueda en malla (criterio MCC), validación cruzada 5 × 5, modelo final y predicciones en prueba, Rank Sum de vectores y de clasificadores. |
| `07_pruebas_estadisticas.py` | Friedman con Iman-Davenport, W de Kendall y Wilcoxon-Holm con bloques = particiones; verificación de la selección en el conjunto de prueba. |
| `08_evaluacion_final.py` | Umbral de Youden con predicciones fuera de fold, calibración, métricas con IC por *bootstrap* por sujeto, evaluación por sujeto. |
| `09_control_edad.py` | Piso de la edad, edad por partición (Mann-Whitney), subconjunto de 38 años o más (con IC en prueba), sensibilidad a los datos clínicos originales, ablación por grupos con 6 variantes (diferencias pareadas y regla de aporte de cada grupo) y ¿el cuello de botella, el descriptor o el vector sin clínicas codifican la edad? |
| `10_interpretabilidad.py` | Permutación, Shapley exacto por grupos (3 jugadores, 160 imágenes), LIME e ICE/PDP por grupo (descriptor, cuello de botella, clínico) del sistema seleccionado. |
| `11_csv_clinicos.py` | Documenta las correcciones de los CSV clínicos originales de NewHandPD. |
| `12_ablacion_correccion.py` | Complementa la ablación: valor p *bootstrap* bilateral de cada diferencia de AUC en prueba (mismos 1000 remuestreos por sujeto, semilla 42) con corrección de Holm por las 5 comparaciones, y aplicación post hoc de la regla de aporte con el AUC en validación cruzada. Comprueba que reproduce los IC del script 09. |
| `13_sesgo_cuello.py` | Sesgo del cuello de botella: posición media en CV y en prueba de los vectores de cada cuello de botella, y cada cuello de botella y cada descriptor seleccionado evaluados solos con LDA (misma malla y criterio), con la caída del AUC entre CV y prueba y la regla de lectura fijada antes de calcular (`regla_sesgo.json`). |
| `14_lime_fidelidad.py` | Fidelidad de LIME en los cuatro casos del sistema seleccionado: R² ponderado del modelo local y suma del intercepto y los coeficientes frente a la probabilidad. Comprueba que reproduce los coeficientes del script 10. |
| `15_descriptores_sin_copias.py` | Repite la selección de descriptores (script 03) sin P4, P25 y P16, sujetos cuyas imágenes son copias de las de P1 y P14 (NewHandPD trae imágenes idénticas entre pacientes). Calcula también la referencia con todos los sujetos en el mismo entorno. |
| `16_vectores_sin_copias.py` | Construye con el procedimiento del script 06 los vectores del descriptor que entra sin las copias (SIFT-BoVW + Sobel-Hist Global) y compara los 16 vectores con y sin los sujetos con copias en la validación. |
| `17_sensibilidad_prueba.py` | Prueba sin P26, P13 y P27 (imágenes repetidas de P2, P15 y P9): métricas con IC, por sujeto, consistencia con la validación cruzada, ablación y modelo de solo edad. Con los 20 sujetos reproduce los scripts 07, 08, 09 y 12. |
| `18_unet_sin_copias.py` | Repite la selección de la variante de U-Net (script 05) sin P4, P25 y P16 (las U-Net no se reentrenan). |
| `19_sensibilidad_cv.py` | Sin reentrenar: validación cruzada sin los sujetos con copias, selección que habría hecho el flujo sin ellas, pruebas de Friedman y Wilcoxon-Holm, y comparación del sistema seleccionado con el alternativo. |
| `20_csv_corregidos.py` | Genera `NewSpiral_fixed.csv` y `NewMeander_fixed.csv` desde los CSV originales y `correcciones_detalle.csv`; con `--comparar` verifica que coinciden con otros archivos corregidos. |

## Criterios de decisión

- **Rank Sum.** Menor es mejor; los empates comparten posición. Métricas: F1 y MCC. En la verificación con el conjunto de prueba hay 8 bloques (4 clasificadores × 2 métricas); con 8 bloques el p mínimo de Wilcoxon es 0,0078, por lo que Wilcoxon-Holm frente a 11 rivales no puede dar significancia: se reporta con esa limitación. En validación cruzada los bloques son las 25 particiones.
- **Regla de desempate** cuando no hay ganador significativo (Friedman no significativo, o Wilcoxon-Holm no separa al primero del resto), en este orden: (1) menor suma de rangos F1 + MCC; (2) mayor estabilidad (menor promedio, sobre los clasificadores, de la desviación estándar de F1 y MCC entre folds); (3) mayor simplicidad (menor dimensión del vector o modelo más simple); (4) en BoVW, menor costo (menos puntos clave y menos palabras); ninguna decisión usa el conjunto de prueba. Sin diferencias significativas es una conclusión válida. La regla está implementada en `comun.rank_sum` (columnas `std_prom` y `dimension`; el script 02 también pasa la dimensión, k); en la corrida de los vectores el empate del primer puesto se había resuelto por el orden alfabético del nombre y después se aplicó la regla, implementada en el código, con el mismo resultado ([`resultados/decisiones.md`](resultados/decisiones.md)).
- **Consistencia CV frente a prueba** (definida antes de ver los resultados de prueba): para los vectores, correlación de Spearman entre el Rank Sum en CV y en prueba con p < 0,05 **y** el vector elegido queda entre los 3 mejores en prueba; para los clasificadores (n = 4), el elegido debe quedar entre los 2 primeros. Si no se cumple se dice "la selección no se confirma".
- **Semillas.** 42 en divisiones, modelos, Shapley, LIME y *bootstrap*; las repeticiones de la validación cruzada usan 42 + r.

## Resultados

[`resultados/`](resultados) se versiona y es la base de las tablas y figuras de la tesis.

| Carpeta | Contenido | Script |
|---|---|---|
| `00_particiones/` | `particiones.csv` (sujeto, clase, conjunto, fold de cada repetición, validación interna de la U-Net), `resumen_particiones.json` y `folds_base.csv` (folds de la repetición 0) | `00` |
| `01_bovw/` | Métricas por fold de la malla de BoVW, Rank Sum de SIFT y ORB, combinación elegida (`02`); `puntos_por_imagen.csv`: puntos clave detectados por imagen y descriptor (`01`) | `01`, `02` |
| `02_descriptores/` | Métricas por fold y Rank Sum de los 23 candidatos, los 3 seleccionados | `03` |
| `03_unet/` | Métricas por fold y Rank Sum de las 4 variantes, Dice e IoU en prueba, la variante elegida | `05` |
| `04_vectores/` | Hiperparámetros elegidos y malla completa, métricas por partición (25), predicciones fuera de fold y en prueba, Rank Sum de vectores y clasificadores, sistema seleccionado (`_por_vector/` guarda el avance por vector) | `06` |
| `05_pruebas/` | Friedman, Wilcoxon-Holm, W de Kendall, p mínimos, consistencia CV–prueba y métricas en prueba con umbral 0,5 | `07` |
| `06_evaluacion_final/` | Umbral de Youden, calibración (Brier), métricas por imagen y por sujeto con IC, curvas ROC y diferencias de AUC | `08` |
| `07_control_edad/` | Ver la tabla siguiente | `09`, `12` |
| `08_interpretabilidad/` | Importancia por grupo (permutación, Shapley por grupos), `shap_grupos_por_imagen.csv` (valor de cada grupo por imagen y error de aditividad), LIME (casos y 160 imágenes), ICE y PDP (solo con la muestra de 100 imágenes, sin duplicados); `lime_casos_fidelidad.csv` (`14`) | `10`, `14` |
| `09_csv_clinicos/` | Correcciones de los CSV clínicos y consistencia por sujeto | `11` |
| `10_sesgo_cuello/` | `posicion_por_cuello.csv`, `componentes_solos.csv` y `regla_sesgo.json` | `13` |
| `decisiones.md` | Situaciones que aparecieron al ejecutar el ajuste (QDA no ajustable, empate en el primer puesto, resuelto con la regla de desempate) | |

Salidas de `07_control_edad/` (script `09`):

| Archivo | Contenido |
|---|---|
| `piso_edad.csv`, `diferencia_auc_sistema_edad.csv` | Solo edad y 3 clínicas (LDA y regresión logística) en validación cruzada y prueba; diferencia de AUC con el sistema |
| `edad_por_particion.csv`, `edad_mann_whitney_entrenamiento_vs_prueba.json` | Edad (n, media, DE muestral, mínimo, máximo y menores de 38) por partición (entrenamiento, prueba, total) y clase; Mann-Whitney bilateral entre entrenamiento y prueba |
| `subconjunto_38_o_mas.json` | Sujetos de 38 años o más; AUC del sistema y de la edad sola (LDA) en prueba (con IC por *bootstrap* por sujeto) y en validación cruzada (por repetición, media y conjunto de las repeticiones) |
| `sensibilidad_datos_originales.csv` | AUC y MCC de la edad sola y del sistema (hiperparámetros fijos) con los datos clínicos corregidos y con los originales de NewHandPD (reconstruidos con `09_csv_clinicos/correcciones_detalle.csv`; género M = 0, F = 1; mano R = 0, L = 1); `sensibilidad_filas_revertidas.json` cuenta las filas del índice que se revierten en cada variable |
| `ablacion_grupos.csv` | Ablación con 6 variantes: solo cuello, solo descriptor, cuello + descriptor, cuello + clínicas, descriptor + clínicas y vector completo |
| `control_reproducibilidad.csv` | Solo si `ablacion_grupos.csv` traía antes las 5 variantes anteriores: comparación de AUC y MCC (validación cruzada y prueba) de esas variantes con su recálculo (tolerancia 0,002) |
| `ablacion_predicciones_prueba.csv`, `ablacion_predicciones_oof.parquet`, `ablacion_metricas_por_particion.csv` | Probabilidades en prueba y fuera de fold (25 particiones) y métricas por partición de cada variante (`_ablacion_parcial/` guarda el avance por variante con una firma de su configuración, no se versiona y se recalcula si la firma cambia) |
| `ablacion_diferencias.csv` | Vector completo menos cada otra variante: diferencia de AUC en prueba con IC del 95 % por *bootstrap* por sujeto y Wilcoxon pareado sobre las 25 particiones (MCC principal, AUC secundaria; Holm por las 5 comparaciones; mediana de la diferencia y particiones a favor de cada lado) |
| `ablacion_aporte_grupos.csv` | Regla de lectura fijada antes de calcular: un grupo aporta solo si quitarlo empeora el AUC en prueba con IC que excluye 0 y el Wilcoxon-Holm sobre el MCC es significativo a favor del completo; incluye el contraste descriptivo `cuello + descriptor − solo descriptor` |
| `ablacion_correccion_prueba.csv` (script `12`) | Valor p *bootstrap* de cada diferencia de AUC en prueba, con Holm, y regla de aporte post hoc con el AUC en validación cruzada |
| `ridge_edad.csv`, `ridge_edad_desde_cuello.json` | Regresión Ridge de la edad (solo sanos de entrenamiento, folds por sujeto) desde el cuello de botella, el descriptor y el vector sin clínicas: R², MAE y MAE de predecir la media |

## Si algo falla

- **El script 01 se detiene en la verificación del HOG:** el preprocesamiento replicado no coincide con el del notebook 01; revisar que las imágenes sean las mismas y los parámetros de `src/config.py`.
- **Memoria llena en el script 03:** bajar `TESIS_N_JOBS` a 2 (los candidatos con HOG 4x4 ya corren en serie).
- **El script 06 se interrumpe:** volver a ejecutarlo; salta los vectores ya terminados (`resultados/04_vectores/_por_vector/`). Lo mismo con el 09: salta las variantes de la ablación ya terminadas (`resultados/07_control_edad/_ablacion_parcial/`, que no se versiona) siempre que su configuración no haya cambiado; si cambió, las recalcula. Si el 09 dice que `correcciones_detalle.csv` falta o está incompleto: `git checkout -- resultados/09_csv_clinicos`.
- **Faltan las carpetas de descriptores:** `src/config.py` busca `tesis_gray_dual_rgb/` y, si no existe, `tesis_gray_single/` (los HOG y Sobel son idénticos en ambas).

## Autor

Daniel Valderrama: trabajo de grado.
