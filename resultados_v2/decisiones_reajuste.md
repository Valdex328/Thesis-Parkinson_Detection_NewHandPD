# Decisiones del reajuste LDA, QDA y XGB (R06-R10), 9-10 de diciembre de 2026

## 1. QDA con `reg_param = 0.0`: no ajustable en los 12 vectores

- **Qué falló.** En la búsqueda en malla de R06 (reajuste), QDA con `reg_param = 0.0` lanzó
  `numpy.linalg.LinAlgError` ("The covariance matrix of class 0 is not full rank") en los 12 vectores.
  Ya había pasado lo mismo en la primera corrida (también en los 12).
- **Por qué.** Es propio de la combinación, no del código: sin regularización, QDA necesita invertir la
  covarianza de cada clase, y en estos vectores la covarianza de la clase 0 no es de rango completo
  (hay combinaciones de variables colineales dentro de esa clase; no se diagnosticó cuáles). Con esa
  matriz singular, la combinación es matemáticamente no ajustable.
- **Qué se hizo.**
  1. Durante la corrida: `motor.py` (arreglo del 9 de diciembre, commit f9c43e2) marca la combinación
     como no ajustable (MCC = NaN, columna `ajustable = False` en la malla) y queda fuera de la selección.
     No hubo que extender el tratamiento a otra excepción.
  2. Como falla en todos los vectores, después de terminar R06-R10 se quitó `0.0` de la malla de QDA en
     `revision_v1/config.py`, con un comentario. Se hizo al final para no cambiar la configuración a mitad
     de la cadena.
- **Efecto.** Ninguno sobre los resultados: la combinación nunca pudo elegirse (NaN). La malla efectiva de
  QDA es 0,01; 0,02; 0,05; 0,1; 0,3; 0,5; 0,7; 0,9; 0,95; 0,99. En `malla_completa.csv` quedan las filas de
  `reg_param = 0.0` con MCC vacío como constancia. Una futura re-ejecución con la malla nueva daría los
  mismos hiperparámetros.

## 2. Ejecución

- Se usó el intérprete del entorno del proyecto (`.venv/Scripts/python.exe`); el `python` del sistema no
  tiene xgboost.
- `REVISION_REAJUSTAR=LDA,QDA,XGB` se definió solo para el proceso de R06 y se verificó que no existía
  antes de R07 (`cadena_R07_R10.log`).
- R06 (reajuste): 22:41 a 01:52, código de salida 0, sin errores de memoria (`REVISION_N_JOBS` = 4 por
  defecto; sin avisos "worker stopped").
- R07 a R10: 01:52 a 02:08, código de salida 0 en los cuatro, sin errores ni avisos de memoria.

## 3. Empate en el primer puesto del Rank Sum de vectores (sin cambio de código)

- **Qué pasó.** En el reajuste, `otsu_resnet + HOG 8x8` y `otsu_resnet + SIFT-BoVW + HOG 8x8` empatan
  exactamente en Rank Sum (29). `comun.rank_sum` ordena con `sort_values` sin criterio de desempate, así
  que el script eligió el primero por orden alfabético del nombre (`otsu_resnet + HOG 8x8`), no por la
  regla de desempate del protocolo (`docs/decisiones_metodologicas.md`, punto 6: Rank Sum → estabilidad →
  simplicidad → prueba).
- **Análisis.** Se aplicó a mano la regla con la definición de estabilidad de `04a` (media sobre los 4
  clasificadores de la desviación estándar de F1 y de MCC; `std_prom` = promedio de ambas), sin mirar la
  prueba:
  - con las 25 particiones: `otsu_resnet + HOG 8x8` 0,1037 frente a 0,1080 → gana HOG 8x8;
  - con los 5 folds base (como en la V1): 0,1136 frente a 0,1204 → gana HOG 8x8;
  - simplicidad (criterio 3, no hace falta llegar): HOG 8x8 solo tiene menos dimensiones que
    SIFT-BoVW + HOG 8x8.
- **Qué se hizo.** Nada en el código: la regla da el mismo vector que eligió el script, así que
  `seleccion_sistema.json` es correcto. Se documenta aquí que la coincidencia no es por diseño del script.
- **Efecto.** Ninguno en esta corrida. Si en una futura corrida hubiera empate, conviene implementar el
  desempate en `rank_sum` (no se hizo para no tocar la regla de selección sin pedirlo).
