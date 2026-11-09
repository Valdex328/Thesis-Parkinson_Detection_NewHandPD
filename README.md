# Detección Automática de la Enfermedad de Parkinson

Trabajo de Grado — Sistema de detección automática de la enfermedad de Parkinson a partir de imágenes de trazados manuales (espirales y meandros) del dataset **NewHandPD with Signals**.

---

## Descripción

El sistema implementa un pipeline multimodal que combina:

1. **Preprocesamiento** de imágenes con CLAHE, redimensionamiento, segmentación (Otsu / HSV) y data augmentation.
2. **Descriptores clásicos** — HOG (4×4, 8×8, 16×16), SIFT-BoVW, ORB-BoVW, Sobel-Hist — evaluados con shallow learning para seleccionar los más discriminantes.
3. **U-Net como extractor de características** — con backbone EfficientNet-B1 y ResNet-18 (torchvision), entrenada con PyTorch en Google Colab. El bottleneck sirve como vector de características profundas.
4. **Características clínicas** — edad, género y mano dominante extraídas de las etiquetas del dataset.
5. **Vector multimodal** — fusión de los mejores descriptores, el bottleneck de la U-Net y las características clínicas.
6. **Clasificadores de shallow learning** — RF, LDA, QDA y XGBoost con validación cruzada GroupKFold (K=5), rank-sum para selección, y fine-tuning.

---

## Estructura del proyecto

```
.
├── preprocesamiento_tesis.ipynb               # Objetivo 1: pipeline de preprocesamiento
├── clasificadores_pruebas.ipynb               # Objetivo 2a: evaluación de descriptores
├── analisis_comparativo_segmentacion.ipynb    # Comparación Otsu vs HSV
├── extraccion_caracteristicas_clinicas.ipynb  # Características clínicas (edad, género, mano)
├── unet_efficientnet_colab.ipynb              # Entrenamiento U-Net EfficientNet (Colab)
├── unet_resnet_colab.ipynb                    # Entrenamiento U-Net ResNet (Colab)
├── analisis_comparativo_unet.ipynb            # Comparación de bottlenecks
├── clasificadores_unet_colab.ipynb            # Clasificadores sobre bottleneck (Colab)
├── concatenacion_vectores_multimodales.ipynb  # Objetivo 2b: fusión de vectores
├── evaluacion_clasificadores_multimodal.ipynb # Objetivo 3: evaluación con vector multimodal
├── evaluacion_manual_vectores.ipynb           # Evaluación individual por vector
│
├── classification_utils.py                    # Utilidades de clasificación compartidas
│
├── results/
│   ├── figures/                               # Gráficas de rank-sum y comparativas
│   └── metrics/                               # Tablas de comparación (xlsx, parquet)
│
├── docs/
│   ├── Project_context.md                     # Descripción detallada de objetivos
│   └── references/                            # Artículos de referencia
│
└── requirements.txt
```

> **Datos no incluidos en el repositorio** — Los archivos de datos (imágenes, vectores de características, modelos entrenados) no se suben por su tamaño (~16 GB). Ver sección *Reproducibilidad* más abajo.

---

## Requisitos

- Python 3.12
- Ver [requirements.txt](requirements.txt)

```bash
pip install -r requirements.txt
```

Los notebooks de Colab (`unet_efficientnet_colab.ipynb`, `unet_resnet_colab.ipynb`) usan PyTorch y torchvision (ya preinstalados en Colab) e instalan `gdown` si no está disponible, al ejecutarse en Google Colab.

---

## Orden de ejecución

```
1. preprocesamiento_tesis.ipynb
       ↓  genera tesis_gray_single/ y tesis_gray_dual_rgb/
2. clasificadores_pruebas.ipynb
       ↓  evalúa descriptores HOG/SIFT/ORB/Sobel
3. analisis_comparativo_segmentacion.ipynb
4. extraccion_caracteristicas_clinicas.ipynb
       ↓  genera tesis_features/clinical_features_*.csv
5. unet_efficientnet_colab.ipynb  (ejecutar en Google Colab)
6. unet_resnet_colab.ipynb        (ejecutar en Google Colab)
       ↓  genera bottleneck_*.npz (descargar de Drive a tesis_gray_*/EfficientNet| ResNet/)
7. analisis_comparativo_unet.ipynb
8. concatenacion_vectores_multimodales.ipynb
       ↓  genera vectores_multimodales/
9. evaluacion_clasificadores_multimodal.ipynb
       ↓  genera resultados_objetivo3/
10. evaluacion_manual_vectores.ipynb
```

---

## Dataset

**NewHandPD with Signals** — Universidade Estadual de Londrina (UEL).

El dataset contiene imágenes de espirales, meandros y señales temporales de 38 sujetos sanos y 32 pacientes con Parkinson. Debe descargarse por separado y colocarse en la raíz del proyecto con la siguiente estructura:

```
Circle/
Meander/
  NewMeander_fixed.csv
Spiral/
  NewSpiral_fixed.csv
TempSignals/
```

---

## Resultados

Los resultados del Objetivo 3 (evaluación del sistema multimodal) se encuentran en `resultados_objetivo3/` (generado localmente al ejecutar el pipeline completo) y los comparativos globales en `results/`.
