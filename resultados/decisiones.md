# Decisiones registradas durante la ejecución de los scripts 06 a 10

Notas sobre tres situaciones que aparecieron al ejecutar el ajuste de LDA, QDA y XGB con mallas ampliadas
(scripts `06_vectores_ajuste_cv.py` a `10_interpretabilidad.py`, 9 y 10 de diciembre de 2026).

## 1. QDA con `reg_param = 0.0`: no ajustable en los 12 vectores

- **Qué falló.** En la búsqueda en malla del script 06, QDA con `reg_param = 0.0` lanzó
  `numpy.linalg.LinAlgError` ("The covariance matrix of class 0 is not full rank") en los 12 vectores,
  tanto con la malla inicial como con la ampliada.
- **Por qué.** Es propio de la combinación, no del código: sin regularización, QDA necesita invertir la
  covarianza de cada clase, y en estos vectores la covarianza de la clase 0 no es de rango completo
  (hay combinaciones de variables colineales dentro de esa clase; no se diagnosticó cuáles). Con esa
  matriz singular, la combinación es matemáticamente no ajustable.
- **Qué se hizo.**
  1. Durante la corrida: `src/motor.py` (commit f9c43e2) marca la combinación como no ajustable
     (MCC = NaN, columna `ajustable = False` en la malla) y queda fuera de la selección. No hubo que
     extender el tratamiento a otra excepción.
  2. Como falla en todos los vectores, después de terminar los scripts 06 a 10 se quitó `0.0` de la malla de
     QDA en `src/config.py`, con un comentario. Se hizo al final para no cambiar la configuración a mitad
     de la cadena.
- **Efecto.** Ninguno sobre los resultados: la combinación nunca pudo elegirse (NaN). La malla efectiva de
  QDA es 0,01; 0,02; 0,05; 0,1; 0,3; 0,5; 0,7; 0,9; 0,95; 0,99. En `04_vectores/malla_completa.csv` quedan
  las filas de `reg_param = 0.0` con MCC vacío como constancia. Una futura re-ejecución con la malla nueva
  daría los mismos hiperparámetros.

## 2. Ejecución

- Se usó el intérprete del entorno del proyecto (`.venv/Scripts/python.exe`); el `python` del sistema no
  tiene xgboost.
- La variable `TESIS_REAJUSTAR=LDA,QDA,XGB` se definió solo para el proceso del script 06 y se verificó que
  no existiera antes de ejecutar el 07.
- Script 06 (reajuste de LDA, QDA y XGB): 22:41 a 01:52, código de salida 0, sin errores de memoria
  (`TESIS_N_JOBS` = 4 por defecto; sin avisos "worker stopped").
- Scripts 07 a 10: 01:52 a 02:08, código de salida 0 en los cuatro, sin errores ni avisos de memoria.

## 3. Empate en el primer puesto del Rank Sum de vectores (desempate ahora en el código)

- **Qué pasó.** Con las mallas ampliadas, `otsu_resnet + HOG 8x8` y `otsu_resnet + SIFT-BoVW + HOG 8x8`
  empatan exactamente en Rank Sum (29). Cuando se ejecutó el script 06, `comun.rank_sum` ordenaba solo por la
  suma de rangos (`sort_values`), así que el empate se resolvió por orden alfabético del nombre
  (`otsu_resnet + HOG 8x8`), no por la regla de desempate del protocolo (sección "Criterios de decisión" del
  `README.md`: Rank Sum, estabilidad, simplicidad, costo).
- **Análisis.** Se aplicó a mano la regla con la definición de estabilidad (media sobre los 4 clasificadores
  de la desviación estándar de F1 y de MCC; `std_prom` = promedio de ambas), sin mirar la prueba:
  - con las 25 particiones: `otsu_resnet + HOG 8x8` 0,1037 frente a 0,1080 → gana HOG 8x8;
  - con los 5 folds base: 0,1136 frente a 0,1204 → gana HOG 8x8;
  - simplicidad (criterio 3, no hace falta llegar): HOG 8x8 solo tiene menos dimensiones que
    SIFT-BoVW + HOG 8x8.
- **Qué se hizo.** La regla se pasó al código: `comun.rank_sum` ahora ordena por (1) menor suma de rangos,
  (2) menor `std_prom` (columna nueva en la salida), (3) menor dimensión si se pasa un diccionario de
  dimensiones (el script 06 lo pasa para los vectores y el 02, k para BoVW) y (4) menor costo en BoVW (menos puntos clave y menos
  palabras; script 02). La columna `posicion` sigue reportando los empates de la suma de rangos.
- **Verificación.** Se recalcularon los Rank Sum desde los CSV de resultados (`cv_resumen_25_particiones.csv`,
  `descriptores_resumen_cv.csv`, `unet_resumen_cv.csv`, `bovw_resumen_cv.csv`), sin reescribirlos: ninguna
  selección cambia (vector `otsu_resnet + HOG 8x8` con 0,1037 frente a 0,1080; clasificador LDA; descriptores
  HOG 16x16, SIFT-BoVW + HOG 8x8 y HOG 8x8; U-Net `otsu_resnet`; SIFT k = 150 con 1 000 puntos y ORB k = 50 con
  250 puntos). En SIFT, las configuraciones con 1 000, 1 500 y 2 000 puntos empatan en todo salvo el costo, y el
  desempate por costo deja 1 000.
- **Efecto.** El mismo resultado de antes, pero ahora por la regla del protocolo y no por el orden alfabético.
  `04_vectores/seleccion_sistema.json` no cambia. Los CSV de Rank Sum de una próxima corrida traerán columnas
  adicionales (`std_prom` y, en vectores, `dimension`).
