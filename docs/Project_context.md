El proyecto realizado en esta carpeta es una tésis de grado que consiste en la realización de un sistema de detección automática de la Enfermedad de Parkinson a partir de imágenes de trazados manuales de curvas (espirales y meandros) realizados por personas tanto sanas como enfermas.

Según los objetivos planteados para esta tésis, lo primero es identificar los métodos de preprocesamiento más adecuados para que estas imágenes sirvan de entrada a una red neuronal tipo U-Net que servirá como extractor de características, cuyo Bottleneck será posteriormente concatenado con características clínicas presentes en las etiquetas de la base de datos. Según la revisión bibliográfica, el descriptor SITF y el ORB son alternativas muy útiles, así como el HOG 4x4, 8x8 y 16x16. Se aplican también filtros de Sobel para tener mejor descripción de los bordes. Sabiendo esto, se crea un pipeline de preprocesamiento que adecue la base de datos para funcionar correctamente con estos descriptores y con la arquitectura U-Net. El pipeline debe incluir redimensionamiento para que todas las imágenes estén del mismo tamaño, se debe hacer data augmentation y debe incluir filtros que mejoren la calidad de las imágenes, así como un proceso de segmentación de las guías y los trazos de los exámenes de la base de datos.

Como segundo objetivo se tiene la conformación de un vector multimodal que incluya la información de los descriptores mencionados anteriormente, el bottleneck de las arquitecturas U-Net que contiene información discriminante para detectar Parkinson y un vector de características clínicas obtenidas de la base de datos.

Para cumplir con el objetivo 2, inicialmente se aplican los descriptores mencionados y se hacen combinaciones entre ellos, para posteriormente analizar su capacidad de detección de la enfermedad de Parkinson, utilizando varios clasificadores de shallow learning. Para seleccionar el mejor descriptor se utiliza rank sum como método no paramétrico y se escogerán los 3 mejores descriptores para fusionarlos con los 4 vectores de las pruebas realizadas con unet explicadas más adelante.

Continunando con el segundo objetivo, se debe seleccionar la red U-Net a utilizar, para lo cual se está considerando una U-Net con módulos ASPP y CBAM en el decodificador ya que son útiles para la segmentación, y utilizar EfficientNet-B1 como backbone debido a su baja demanda computacional en comparación a otras arquitecturas. Adicionalmente se realizan pruebas con ResNet18 para comparar su desempeño frente a EfficientNet. El entrenamiento de la U-Net se realizará con imágenes + máscaras obtenidas del preprocesamiento con archivos .npz. Para este objetivo se hacen cuatro pruebas, obteniendo cuatro bottlenecks: 
    imagenes en escala de grises + segmentación otsu en efficientnet y en resnet
    imagenes en escala de grises + segmentación hsv en efficientnet y en resnet
Para evaluar cual arquitectura y método de segmentación funciona mejor se hace también rank sum.

como último paso del segundo objetivo, se extrae información de la edad, género y mano dominante de los pacientes y el grupo de control.

La idea es crear combinaciones entre los 3 mejores descriptores, los 4 bottlenecks de las pruebas con la U-Net y el vector de características clínicas.

El tercer objetivo de la tesis es implementar 3 clasificadores de shallow learning para detectar la presencia o ausencia de la enfermedad con el vector multimodal conformado en el segundo objetivo. Para esto, se utilizan no 3 sino 4 clasificadores: RF, LDA, QDA y XGBoost. Se debe hacer Cross Validation con K=5 y aplicar nuevamente rank sum para ver qué vector es más discriminante y generaliza mejor. De igual manera se debe conservar la información de cual clasificador funciona mejor, por lo que se debe rankear tanto la combinación de vectores como los clasificadores de manera separada. Además, se debe incluir una etapa de fine tuning de los clasificadores, para obtener el mejor desempeño posible.

El cuarto y último objetivo consiste en la evaluación del sistema de detección de parkinson. Para este objetivo se plantean las siguientes actividades:

Actividad 4.1. Implementación de técnicas de particionamiento de la base de datos de vectores de características para evaluar la capacidad de generalización de los modelos de aprendizaje implementados.  
Actividad 4.2. Utilización  de técnicas estadísticas para verificar la existencia de diferencias significativas en las métricas de desempeño de los modelos de aprendizaje superficial implementados.
Actividad 4.3. Definición de los alcances y limitaciones de los modelos  implementados a partir del análisis estadístico de las métricas obtenidas.
Actividad 4.4. Identificación y selección de técnicas de interpretación de modelos, adecuadas para los clasificadores utilizados a partir de la revisión de la literatura. 
Actividad 4.5. Implementación de las técnicas de interpretación seleccionadas para los modelos empleados e identificación de las características más influyentes durante el proceso de clasificación de una imagen de entrada. 

