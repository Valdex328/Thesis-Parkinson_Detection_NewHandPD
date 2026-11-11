# Decisiones metodológicas

Resumen del protocolo y de los criterios fijados para el análisis de resultados. Sirve para que cualquier lector pueda saber **qué se decidió, en qué orden y con qué limitaciones**.

## Protocolo experimental

- **Datos.** 66 sujetos (31 con EP, 35 sanos), imágenes de espiral y meandro.
- **División por sujeto.** 46 sujetos de entrenamiento (4 048 imágenes: originales y aumentadas) y 20 de prueba (160 imágenes, solo originales).
- **Validación cruzada.** `StratifiedGroupKFold`, K = 5, agrupada por sujeto, semilla 42.
- **Observación sobre la validación.** La validación cruzada sin *fine tuning* evalúa solo con imágenes originales; la de `GridSearchCV` (con *fine tuning*) evalúa con todas las imágenes del fold, incluidas las aumentadas. No hay fuga porque la división es por sujeto. `scripts/exportar_resultados_multimodal.py` guarda ambas (columna `Validacion` = `originales` | `todas`).
- **Fine tuning.** `GridSearchCV` con `scoring='recall'`, sin validación cruzada anidada.
- **Métricas.** Siempre se exportan las seis (AUC-ROC, *balanced accuracy*, F1, sensibilidad, especificidad, MCC). Las dos principales para el Rank Sum y las pruebas son **F1 y MCC**.

## Candidatos y clasificadores

- 12 vectores multimodales = 3 descriptores (HOG 16x16, HOG 8x8, SIFT-BoVW + Sobel-Hist global) × 4 cuellos de botella de la U-Net (ResNet / EfficientNet × Otsu / HSV), más las características clínicas.
- 4 clasificadores: RF, LDA, QDA y XGBoost, en dos configuraciones: sin y con *fine tuning*.

## Decisiones tomadas

1. Los descriptores y la U-Net **no se re-ejecutan**: solo se recalcula su Rank Sum con F1 + MCC a partir de las medias por fold ya guardadas.
2. Desde el Rank Sum de los vectores multimodales en adelante se usa el conjunto de prueba, pero **solo para comparar y verificar** la selección hecha con validación cruzada, no para seleccionar.
3. El *fine tuning* **no se re-ejecuta** (3–4 h); se usan los hiperparámetros ya guardados.
4. **Rank Sum:** menor es mejor. Con F1 + MCC hay 8 bloques (4 clasificadores × 2 métricas) para vectores, descriptores y U-Net, y 24 rangos (12 vectores × 2 métricas) para comparar clasificadores. Con 8 bloques el p mínimo de Wilcoxon es 0,0078, de modo que Wilcoxon-Holm frente a 11 rivales no puede dar significancia: se reporta y se interpreta con esa limitación.
5. **Criterio de consistencia CV frente a prueba** (definido antes de ver los resultados de este análisis; no se ajustó después):
   - Vectores (n = 12): correlación de Spearman entre el Rank Sum en CV y en prueba con p < 0,05 (ρ ≈ ≥ 0,58) **y** el vector elegido en CV queda entre los 3 mejores en prueba.
   - Clasificadores (n = 4; el p mínimo posible es 0,083): solo se compara el orden y el elegido debe quedar entre los 2 primeros.
   - Se evalúa con y sin *fine tuning*. Si no se cumple se dice "la selección no se confirma", no "no es robusta".
6. **Regla de desempate** cuando no hay ganador significativo (Friedman no significativo, o Wilcoxon-Holm no separa al primero del resto), en este orden: (1) menor suma de rangos F1 + MCC; (2) mayor estabilidad (menor desviación estándar de F1 y MCC entre folds); (3) mayor simplicidad (menor dimensión del vector o modelo más simple); (4) el conjunto de prueba solo para confirmar y, si nada decide, como último desempate.
7. Sin diferencias significativas es una conclusión válida. No se re-ejecutan clasificadores quitando características poco influyentes y no se hace ANOVA por imagen.

## Transparencia

- Antes de aplicar el análisis con el conjunto de prueba ya se habían visto los resultados de prueba de los 3 mejores vectores (por ejemplo, LDA con HOG 8x8: AUC 0,89 en prueba frente a 0,966 en CV) y los resultados de interpretabilidad (permutación, ICE/PDP y LIME sobre las imágenes de prueba, SHAP sobre 100 imágenes).
- Las definiciones adicionales fijadas en el análisis (qué se entiende por "elegido en CV", cómo se agregan la estabilidad y la simplicidad) están escritas en el notebook `notebooks/04a_pruebas_estadisticas.ipynb` antes de los resultados que usan.
- El Rank Sum con 6 métricas (versión original) y los análisis anteriores se conservan en [`archivo/`](../archivo/README.md).
- La selección del vector final por la regla de desempate (HOG 16x16) **no se confirma** con el criterio de consistencia en el conjunto de prueba; con LDA, HOG 8x8 rinde algo mejor en prueba (F1 0,845 frente a 0,810) con el mismo AUC. Ambos resultados se reportan.
