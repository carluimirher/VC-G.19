# Práctica 5 · Filtros faciales adaptativos según la edad

## Autores: Alejandro David Fariña Afonso y Carlos Luis Miranda Hernández

El prototipo convierte la webcam en un espejo interactivo. Un clasificador EfficientNetV2B0, entrenado con FairFace, estima el rango de edad aparente del rostro. Esa estimación provoca una reacción visual en directo: el sistema selecciona un efecto de envejecimiento o rejuvenecimiento y adapta su intensidad al rango predicho. Los centros de los ojos sirven para colocar el efecto sobre el rostro cuando cambia su posición, tamaño o inclinación.

## 1. Elección del dataset

En la primera prueba se usó UTKFace con ResNet50. Su edad se extraía del nombre de cada archivo, lo que requería validar los nombres, agrupar las edades individuales en intervalos y revisar los duplicados al preparar las particiones. Se pasó a FairFace para disponer de más imágenes, partir de recortes faciales y trabajar con etiquetas que ya venían agrupadas por edad. Se utilizó la versión `0.25` de Hugging Face. [UTKFace](https://github.com/aicip/UTKFace) · [Versión utilizada](https://huggingface.co/datasets/HuggingFaceM4/FairFace)

Las nueve etiquetas de FairFace se agruparon en cinco clases para graduar los efectos del prototipo. La distribución resultante muestra el peso de la clase 20–39 y el menor número de ejemplos de 60+.

| Clase | Etiquetas originales de FairFace | Entrenamiento | Validación | Test |
| --- | --- | ---: | ---: | ---: |
| 0–9 | 0–2 y 3–9 | 10.321 | 1.821 | 1.552 |
| 10–19 | 10–19 | 7.708 | 1.361 | 1.180 |
| 20–39 | 20–29 y 30–39 | 38.063 | 6.717 | 5.628 |
| 40–59 | 40–49 y 50–59 | 14.393 | 2.540 | 2.148 |
| 60+ | 60–69 y `more than 70` | 3.070 | 542 | 439 |
| **Total** | | **73.555** | **12.981** | **10.947** |

En el cuaderno de preparación, `extraer_registro()` valida la etiqueta, corrige la orientación EXIF y calcula un hash SHA-256 a partir de las dimensiones y los píxeles RGB. Antes de crear las particiones se excluyeron 111 registros con etiquetas de edad contradictorias y 104 copias exactas. Si una copia aparecía en ambas particiones oficiales con la misma etiqueta, se conservó la de validación. La validación oficial limpia se reservó como test. Del entrenamiento oficial limpio se tomó un 15 % para validación mediante una división estratificada con semilla 42. Se comprobó que las particiones no compartieran rutas ni hashes. [Preparación de FairFace](preparacion.ipynb) · [Registro de descartes](fairface_limpio/descartes.csv) · [Distribución por clase](fairface_limpio/distribucion.csv)

## 2. Entrenamiento

Durante el desarrollo se probaron ResNet50 y variantes de EfficientNet, incluida EfficientNetV2L. Se eligió EfficientNetV2B0 por el equilibrio entre el tiempo disponible para entrenar, el tamaño de la red y las métricas de validación obtenidas. El modelo carga pesos de ImageNet y añade una cabeza de clasificación con promedio espacial global, capas densas de 256 y 128 unidades con Swish, `dropout` y una salida `softmax` de cinco clases. El conjunto tiene 6.280.789 parámetros. [Arquitectura EfficientNetV2, Tan y Le](https://arxiv.org/abs/2104.00298)

`DatasetEdad` corrige la orientación y prepara entradas RGB de 224 × 224 píxeles en el rango 0–255, que recibe la normalización interna de la red. `crear_dataset()` forma lotes de 128 imágenes y mezcla el orden durante el entrenamiento. En esa partición, cada muestra recibe un peso inversamente proporcional a la frecuencia de su clase, calculado con `compute_class_weight()`. Así las clases con menos ejemplos tienen más peso en la función de pérdida.

<p align="center">
  <img src="images/Data_augmentation.png" alt="Ocho variaciones de un mismo recorte facial generadas durante el aumento de datos">
</p>

*Figura 1. Aumento de datos aplicado a un mismo recorte facial.*

Cada panel muestra una variante de la misma imagen. Los volteos, giros pequeños, cambios de escala, desplazamientos y ajustes de contraste mantienen la etiqueta de edad. Durante el entrenamiento, estas transformaciones exponen al modelo a variaciones de encuadre e iluminación similares a las que puede encontrar al recibir nuevos recortes.

| Fase | Capas entrenadas | Tasa de aprendizaje inicial |
| --- | --- | ---: |
| Transferencia de aprendizaje | Solo la cabeza de clasificación | 0,001 |
| Ajuste fino (*fine-tuning*) | Cabeza y capas superiores de la base (`block5`, `block6` y `top_`), con la normalización por lotes congelada | 0,00003 |

El ajuste fino parte del modelo de transferencia con menor pérdida de validación. Este fragmento habilita el entrenamiento de la base y controla qué capas se actualizan durante la segunda fase.

```python
base_model.trainable = True
for layer in base_model.layers:
    layer.trainable = (
        layer.name.startswith(('block5', 'block6', 'top_'))
        and not isinstance(layer, layers.BatchNormalization)
    )
```

`compilar()` configura Adam y entropía cruzada categórica con etiquetas enteras. `crear_callbacks()` reduce la tasa de aprendizaje cuando la pérdida de validación se estanca, aplica parada temprana y guarda el mejor modelo de cada fase y un punto de control por época. `recuperar_checkpoint()` reanuda la última época completa con el estado del optimizador. El cuaderno se ejecuta desde `P5` con Keras, PyTorch con CUDA y las particiones preparadas en el apartado 1.

### 2.1 Resultados del entrenamiento de EfficientNetV2B0

Los historiales de EfficientNetV2B0 registran 11 épocas de transferencia y 17 de ajuste fino.

<p align="center">
  <img src="images/curvas_de_aprendizaje_del_fine_tuning.png" alt="Curvas de exactitud y pérdida en entrenamiento y validación para las dos fases de EfficientNetV2B0">
</p>

*Figura 2. Curvas de exactitud y pérdida por época para entrenamiento y validación.*

El panel izquierdo muestra la proporción de aciertos y el derecho, la pérdida del modelo. La línea discontinua separa la transferencia de aprendizaje del ajuste fino. Tras el cambio, la máxima exactitud de validación pasa del 57,8 % al 70,6 % y la menor pérdida baja de 0,998 a 0,733. Al final, la pérdida de entrenamiento sigue descendiendo y la de validación oscila, lo que justifica conservar la época con menor pérdida de validación.

De cada fase se evaluó el modelo con menor pérdida de validación. El ajuste fino obtuvo un F1 macro de 0,672 en validación frente a 0,547 de la transferencia y se exportó como `mejor_modelo_edad.keras`. Después se evaluaron ambos modelos sobre las 10.947 imágenes del test completo. [Selección en validación](efficientnetv2b0_fairface/seleccion.json) · [Salida del test](efficientnetv2b0_fairface/resultados_test.csv)

| Métrica en test | Transferencia | Ajuste fino |
| --- | ---: | ---: |
| Exactitud global | 57,08 % | **69,47 %** |
| F1 macro | 0,5373 | **0,6616** |
| Exactitud balanceada | 58,37 % | **70,58 %** |
| Distancia media entre rangos | 0,488 | **0,319** |
| Tiempo medio de inferencia en GPU | 147,42 ms | 153,34 ms |

La exactitud global mide la proporción total de aciertos. El F1 macro promedia por igual el equilibrio entre precisión y exhaustividad de cada clase, y la exactitud balanceada promedia el acierto por clase. La distancia mide cuántos rangos separan la predicción de la etiqueta. El tiempo en GPU se midió repitiendo la inferencia de una imagen tras el calentamiento.

<p align="center">
  <img src="images/grafica.png" alt="Exactitud global, F1 macro y exactitud balanceada en el test completo para las dos fases">
</p>

*Figura 3. Comparación de las dos fases de entrenamiento en el test completo de FairFace.*

Cada grupo muestra la exactitud global, el F1 macro y la exactitud balanceada del modelo de una fase. Con el ajuste fino, la exactitud global sube 12,39 puntos porcentuales y la balanceada, 12,21. La mejora en las métricas que dan el mismo peso a cada rango indica que el resultado se sostiene al evaluar por igual las clases de edad, pese al desequilibrio del test.

<p align="center">
  <img src="images/matriz_de_confusion.png" alt="Matrices de confusión de transferencia y ajuste fino, normalizadas por rango real">
</p>

*Figura 4. Matrices de confusión de la transferencia de aprendizaje y del ajuste fino.*

Las filas representan la clase real y las columnas, la predicha. La diagonal muestra la proporción de aciertos dentro de cada rango y las demás celdas indican con qué rangos se confunde. La mayor mejora se observa en 40–59, del 43 % al 66 %. Tras el ajuste fino, el 24 % de las imágenes de 10–19 todavía se clasifica como 20–39, una confusión que la exactitud global no permite ver. El rango 10–19 sigue teniendo el menor F1 por clase (0,47).

<p align="center">
  <img src="images/visualizacion_de_errores.png" alt="Doce predicciones erróneas del modelo ajustado con etiqueta, clase predicha y puntuación">
</p>

*Figura 5. Doce errores del modelo ajustado en el test de FairFace.*

Cada recorte indica la etiqueta del dataset, la clase predicha y la puntuación softmax asignada a esa clase. En la muestra aparecen confusiones entre rangos vecinos y ejemplos con perfiles, reflejos en las gafas o poca nitidez. El último recorte se clasificó como 10–19 con una puntuación del 87 %, aunque su etiqueta era 20–39. Este caso ilustra que el modelo puede equivocarse incluso cuando da una puntuación alta.

## 3. Comparativa de los modelos EfficientNet, EfficientNet + RetinaFace y DeepFace + RetinaFace

Se evaluaron en CPU las mismas 100 imágenes de FairFace para las tres configuraciones. Las dos primeras usan los mismos pesos de EfficientNetV2B0 para medir el efecto de la detección y la alineación adicionales sobre imágenes que ya están recortadas. La tercera combina ese detector con el estimador de edad de DeepFace. [Cuaderno del ejercicio](Ejercicio_1.ipynb) · [RetinaFace, Deng y colaboradores](https://arxiv.org/abs/1905.00641) · [DeepFace](https://github.com/serengil/deepface)

| Configuración | Función y procesamiento |
| --- | --- |
| EfficientNetV2B0 | `medir_efficientnet()` clasifica el recorte original de FairFace. |
| EfficientNetV2B0 + RetinaFace | `medir_efficientnet_retinaface()` clasifica el rostro alineado y, si falla la detección, reutiliza el recorte original. |
| DeepFace + RetinaFace | `medir_deepface()` obtiene una edad numérica con `DeepFace.analyze()` y la asigna a un rango mediante los umbrales 10, 20, 40 y 60. |

Las métricas, las matrices de confusión y los tiempos de procesamiento se analizan en el apartado 6.

## 4. Funcionamiento del filtro facial en directo

### 4.1 Objetivo y flujo de procesamiento

El objetivo es que la edad aparente estimada produzca un cambio visible en la imagen de la webcam. EfficientNetV2B0 determina el rango de edad y, junto con el modo activo, decide qué efecto aplicar y con qué intensidad. Los centros de los ojos determinan dónde colocar el efecto y cómo orientarlo.

```mermaid
flowchart LR
    A["Fotograma de la webcam"] --> B["Detección SSD y recorte facial"]
    B --> C["EfficientNetV2B0 y suavizado de la predicción"]
    B --> D["Centros de los ojos con Haar y geometría facial"]
    C --> E["Selección del efecto según el rango y el modo"]
    D --> F["Máscara y mezcla del efecto"]
    E --> F
    F --> G["Fotograma mostrado"]
```

### 4.2 Detección del rostro y estimación de edad

1. `ejecutar_webcam()` captura los fotogramas con OpenCV, los redimensiona a 640 × 480 píxeles y los refleja horizontalmente para que la ventana funcione como un espejo.
2. `detectar_cara()` prepara una entrada de 300 × 300 para el detector SSD. Filtra cajas con confianza inferior a 0,65 o lados menores de 36 píxeles y conserva la de mayor área para seleccionar el rostro principal de la escena.
3. `predecir_rostro()` recibe el recorte antes de aplicar el efecto. Convierte de BGR a RGB y llama a `preparar_rgb()` para obtener una entrada de 224 × 224. `probabilidades_edad()` devuelve las cinco puntuaciones del clasificador.

```python
def predecir_rostro(rostro_bgr):
    rgb = Image.fromarray(cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2RGB))
    return probabilidades_edad(preparar_rgb(rgb)[None])[0]
```

### 4.3 Localización de los ojos y sistema de coordenadas facial

`centros_ojos()` busca candidatos con una cascada Haar sobre la zona comprendida entre el 12 % y el 58 % de la altura del recorte, después de convertirla a escala de grises y ecualizar su histograma. La pareja debe quedar a ambos lados del eje medio y respetar límites de separación horizontal y diferencia de altura. Entre las parejas válidas se elige la más cercana a la separación esperada, penalizando la diferencia de altura.

Con los dos centros, `geometria_filtro()` calcula el punto medio $\mathbf{c}$, la distancia interocular $d$, el vector unitario $\mathbf{e}$ que une los ojos y su perpendicular $\mathbf{n}$. Un punto del efecto definido en coordenadas faciales $(u,v)$ se coloca en el recorte mediante

$$
\mathbf{p}(u,v) = \mathbf{c} + d\,(u\,\mathbf{e} + v\,\mathbf{n}).
$$

La distancia interocular ajusta la escala cuando la cara se acerca a la cámara y la dirección entre los ojos orienta el efecto cuando la cabeza se inclina.

### 4.4 Selección, generación e integración del efecto

El modo natural suaviza los rangos más jóvenes e intensifica la textura de los mayores. El modo invertido simula el envejecimiento de los primeros y el rejuvenecimiento de los segundos. En ambos modos, el rango intermedio recibe un suavizado leve.

| Rango estimado | Modo natural | Modo invertido |
| --- | --- | --- |
| 0–9 | Suavizado · 90 % | Envejecimiento · 95 % |
| 10–19 | Suavizado · 65 % | Envejecimiento · 75 % |
| 20–39 | Suavizado · 25 % | Suavizado · 25 % |
| 40–59 | Envejecimiento · 50 % | Suavizado · 75 % |
| 60+ | Envejecimiento · 90 % | Suavizado · 95 % |

- Rejuvenecimiento. `suavizar_rostro()` combina el recorte original con un filtrado bilateral que reduce la textura de la piel y conserva sus bordes. Aplica una segunda pasada por encima del 70 % de intensidad y añade un pequeño aumento de luminosidad proporcional a la intensidad.
- Envejecimiento. `envejecer_rostro()` obtiene los detalles de alta frecuencia restando al recorte una copia desenfocada. Reincorpora esos detalles para realzar la textura y reduce la saturación en HSV. `dibujar_arrugas()` añade líneas oscuras suavizadas en la frente, el contorno de los ojos y los surcos nasolabiales.
- Integración en el fotograma. `mascara_facial()` genera una elipse orientada y atenúa el efecto cerca de los ojos, los labios y los bordes del recorte. `aplicar_filtro_edad()` usa la máscara como peso por píxel. Un peso de 0 conserva el original, uno de 1 aplica el resultado del filtro y los valores intermedios producen una transición gradual.

```python
mascara = mascara[..., None]
resultado = (
    rostro.astype(np.float32) * (1 - mascara)
    + modificado.astype(np.float32) * mascara
)
```

### 4.5 Estabilidad temporal y ejecución

`fotogramas_filtros_edad()` combina el 65 % del valor anterior con el 35 % de la observación nueva, tanto para las posiciones de los ojos como para las puntuaciones de edad. Elige la clase con `argmax()` sobre las puntuaciones suavizadas. Para limitar el coste de inferencia, deja pasar 0,32 segundos desde el final de una estimación antes de volver a clasificar.

Si el rostro desaparece o cambia bruscamente de posición, el estado del seguimiento se reinicia. Ante un perfil marcado o una oclusión que impida detectar una pareja de ojos válida, la aplicación puede seguir mostrando el rango estimado y pausa el efecto hasta recuperar los puntos faciales.

Para abrir la demo, ejecuta los apartados 1 y 3 del cuaderno 04 desde `P5` en una sesión local con OpenCV y acceso a la cámara. Se cargan `mejor_modelo_edad.keras`, `clases.json` y los archivos SSD `deploy.prototxt.txt` y `res10_300x300_ssd_iter_140000.caffemodel`. La última celda llama a `ejecutar_webcam()` y abre la ventana en modo invertido. Pulsa I para cambiar de modo y Q o Esc para salir.

## 5. Ejercicio de temática libre

El ejercicio libre consiste en una pizarra virtual interactiva controlada en tiempo real mediante gestos de la mano a través de la webcam. Utiliza la API de tareas de visión de MediaPipe (`HandLandmarker`) en modo `LIVE_STREAM` junto con OpenCV y NumPy para detectar los *landmarks* de la mano y traducir configuraciones de dedos levantados en acciones de dibujo, selección de color, borrado y reinicio del lienzo.

### 5.1 Detección de landmarks y estado de los dedos

El script abre la cámara con `cv2.VideoCapture(0)`, invierte horizontalmente cada fotograma para ofrecer una vista de espejo y envía las imágenes convertidas a RGB mediante `landmarker.detect_async()` hacia el *callback* `on_result()`, que actualiza la última detección disponible (`latest`).

Para interpretar los gestos sin depender de un umbral fijo en píxeles, `dedos_levantados()` mide distancias euclídeas en 2D (`dist_2d()`) escaladas al ancho y alto del fotograma:

- **Índice, corazón, anular y meñique.** Se consideran levantados cuando la distancia entre la muñeca (`hand[0]`) y la punta del dedo (`8`, `12`, `16` y `20`) supera en un 20 % la distancia entre la muñeca y la articulación PIP correspondiente (`6`, `10`, `14` y `18`).
- **Pulgar.** Combina dos condiciones: que la punta (`hand[4]`) esté más lejos de la muñeca que la articulación IP (`hand[2]`) con un factor de `1.2`, y que la distancia desde la base del meñique (`hand[17]`) a la punta del pulgar sea al menos `1.1` veces mayor que hacia la articulación `hand[3]`, ayudando a distinguir cuando el pulgar se separa lateralmente.

### 5.2 Gestos, lienzo y paleta de colores

El lienzo de dibujo (`canvas`) y su máscara booleana de píxeles activos (`drawn_mask`) se inicializan con el tamaño del primer fotograma capturado. Al final de cada iteración, `frame[drawn_mask] = canvas[drawn_mask]` superpone únicamente los trazos realizados sobre el vídeo en directo.

| Gesto o estado | Condición detectada | Acción realizada |
| --- | --- | --- |
| Reinicio del lienzo | Todos los dedos levantados durante 2 segundos (`inicio_mano_abierta`) | Limpia `canvas` y `drawn_mask` una vez (`check = True`) hasta que se cierre algún dedo. |
| Pincel | Solo el índice levantado (`indice` activo y `corazon` inactivo) | Traza líneas continuas en `canvas` con `pintar_trazo()` usando `current_color` y muestra un marcador circular en el fotograma. |
| Paleta de colores | Corazón levantado (`corazon` activo y sin haber fijado color en ese gesto) | Superpone `paletaColores.png` centrada (`preparar_paleta()` y `superponer_paleta()`), lee el color bajo el dedo corazón y lo confirma al levantar el pulgar. |
| Goma de borrar | Pulgar levantado (`pulgar` activo y `corazon` inactivo) | Borra píxeles en un radio de 18 píxeles mediante `borrar_trazo()`, actualizando `drawn_mask` a `False` en las zonas tocadas. |

### 5.3 Recursos y ejecución

El script requiere `mediapipe`, `opencv-python` y `numpy`, además de tener disponibles en el directorio de trabajo el modelo `hand_landmarker.task` y la imagen `paletaColores.png` (que se carga con `cv2.IMREAD_UNCHANGED` para aprovechar su canal alfa o, en su defecto, construir una máscara circular). La ejecución se detiene pulsando la tecla `Esc`.

## 6. Validación comparativa de los tres modelos

### 6.1 Muestra y métricas globales

Las tres configuraciones del apartado 3 se evaluaron sobre 100 imágenes, con 20 por cada rango de edad, seleccionadas con semilla 42 de `fairface_limpio/test.csv`. Este conjunto procede de la validación oficial de FairFace. Para seleccionar los pesos de EfficientNetV2B0 se usó la partición interna de validación descrita en el apartado 2.1. [Resultados globales](comparativa_edad/comparativa_tres_modelos_test_20_por_clase.csv) · [Resultados por rango](comparativa_edad/comparativa_por_clase_test_20_por_clase.csv) · [Predicciones por imagen](comparativa_edad/predicciones_tres_modelos_test_20_por_clase.csv)

| Configuración | Exactitud | F1 macro | Exactitud balanceada | Distancia media entre rangos |
| --- | ---: | ---: | ---: | ---: |
| EfficientNetV2B0 | **74 %** | **0,7414** | **74 %** | **0,26** |
| EfficientNetV2B0 + RetinaFace | 72 % | 0,7196 | 72 % | 0,31 |
| DeepFace + RetinaFace | 29 % | 0,1706 | 29 % | 0,95 |

La exactitud global y la balanceada coinciden porque cada rango aporta el mismo número de imágenes. La distancia media mide cuántos rangos separan, en promedio, cada predicción de su etiqueta real.

<p align="center">
  <img src="comparativa_edad/metricas_globales.png" alt="Exactitud global, F1 macro y exactitud balanceada para las tres configuraciones">
</p>

*Figura 6. Exactitud, F1 macro y exactitud balanceada de las tres configuraciones en la muestra de 100 imágenes.*

Cada grupo de barras corresponde a una configuración. EfficientNetV2B0 obtiene la mayor exactitud y el mayor F1 macro. La ventaja de 74 % frente a 72 % equivale a dos aciertos sobre la variante con RetinaFace en esta muestra. El F1 macro de DeepFace + RetinaFace (0,1706) resume el bajo rendimiento medio al dar el mismo peso a los cinco rangos.

### 6.2 Aciertos por rango y errores de clasificación

<p align="center">
  <img src="comparativa_edad/accuracy_por_rango.png" alt="Proporción de aciertos por rango de edad de las tres configuraciones">
</p>

*Figura 7. Proporción de aciertos por rango de edad en las tres configuraciones.*

Las barras comparan los aciertos de los modelos para cada rango real. Con RetinaFace, EfficientNet acierta dos imágenes más en 0–9 (de 80 % a 90 %) y una más en 40–59 (de 80 % a 85 %). A la vez, pierde tres aciertos en 10–19 (del 60 % al 45 %) y dos en 20–39 (del 75 % al 65 %). Cada rango contiene 20 imágenes, de modo que un acierto más o menos cambia su barra en cinco puntos porcentuales.

<p align="center">
  <img src="comparativa_edad/comparacion_tres_modelos.png" alt="Tres matrices de confusión normalizadas por rango real para EfficientNetV2B0 y las dos configuraciones con RetinaFace">
</p>

*Figura 8. Matrices de confusión de EfficientNetV2B0 y de las dos configuraciones con RetinaFace.*

Las filas muestran el rango real y las columnas, cómo se distribuyen sus predicciones. El 40 % de las imágenes de 10–19 se clasifica como 0–9 con EfficientNet + RetinaFace, frente al 25 % con EfficientNet sobre el recorte original. DeepFace concentra 73 predicciones en 20–39 y obtiene cero aciertos en 0–9, 10–19 y 60+. Esta confusión puede cambiar el efecto visible. En modo invertido, clasificar un rostro de 0–9 como 20–39 aplicaría un suavizado leve en lugar del envejecimiento intenso.

RetinaFace encontró 99 de los 100 rostros en el experimento con EfficientNet. El nuevo recorte corrigió seis predicciones e introdujo ocho errores. Incluso con detecciones válidas, el recorte y la alineación pueden cambiar el rango predicho.

### 6.3 Tiempo de inferencia y elección para la webcam

| Configuración | Tiempo medio por imagen | Mediana por imagen |
| --- | ---: | ---: |
| EfficientNetV2B0 | **179,49 ms** | **175,07 ms** |
| EfficientNetV2B0 + RetinaFace | 2.000,52 ms | 1.999,09 ms |
| DeepFace + RetinaFace | 2.168,27 ms | 2.162,46 ms |

<p align="center">
  <img src="comparativa_edad/tiempos_inferencia.png" alt="Mediana del tiempo total de inferencia en CPU por imagen para las tres configuraciones">
</p>

*Figura 9. Mediana del tiempo de procesamiento por imagen en CPU.*

Cada barra muestra la latencia mediana tras el calentamiento. Las configuraciones con RetinaFace incluyen la detección y la alineación. Con el mismo clasificador de edad, añadir estas etapas aumenta la mediana de 175,07 a 1.999,09 ms, unas 11,4 veces. Esta diferencia cuantifica el coste de volver a detectar un rostro sobre un recorte ya disponible y condiciona la frecuencia con que podría actualizarse la estimación en directo.

En esta muestra, EfficientNetV2B0 sobre el recorte original obtuvo la mayor exactitud y el menor tiempo de procesamiento. Por eso, en la webcam se reutiliza el recorte del detector SSD como entrada del clasificador.

## 7. Comparativa de estimación numérica de edad: SVR frente a DeepFace.analyze

Como complemento a la clasificación por rangos de edad, se evaluó un enfoque clásico de regresión numérica continua basado en **SVR** (*Support Vector Regression*) frente a la estimación numérica de edad obtenida mediante `DeepFace.analyze(..., actions=["age"])`.

### 7.1 Configuración del experimento y muestras

El modelo clásico se entrenó y evaluó sobre **UTKFace**, con **23.709** imágenes únicas tras filtrar nombres repetidos y extraer la edad numérica previa al primer guion bajo. La partición se realizó en proporción 80/20 (**18.967** muestras de entrenamiento y **4.742** de test).

- **Modelo clásico (`SVR`)**: Extracción de características en GPU con `ResNet18` preentrenada (sin capa de clasificación final, obteniendo vectores de 512 dimensiones) seguida de un *pipeline* de `StandardScaler`, `PCA(n_components=128)` y `SVR(kernel="rbf", C=10.0, epsilon=1.0)`.
- **Curva de crecimiento**: Se entrenó el mismo *pipeline* sobre fracciones del 10 %, 25 %, 50 %, 75 % y 100 % de la partición de entrenamiento (1.896 a 18.967 muestras), evaluando siempre sobre el conjunto de test completo (4.742 imágenes).
- **Comparación directa con `DeepFace.analyze`**: Ambos sistemas se evaluaron sobre un subconjunto reproducible de **200** imágenes de test usando `enforce_detection=False` en `DeepFace.analyze`. También se reporta el rendimiento del `SVR` sobre las 4.742 imágenes completas del test.

### 7.2 Resultados frente a DeepFace.analyze y curva de crecimiento

En el subconjunto común de 200 imágenes de test, el modelo `SVR` obtiene menor error de predicción numérica, mayor coeficiente de determinación $R^2$ y menor latencia media por imagen que `DeepFace.analyze`.

| Configuración / Métrica | MAE (años) | RMSE (años) | $R^2$ | Tiempo total | Tiempo por imagen |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SVR` + PCA + `ResNet18` (200 imgs) | **8,9944** | **12,1797** | **0,6267** | **24,056 s** | **120,282 ms** |
| `DeepFace.analyze` (200 imgs) | 11,9750 | 15,5636 | 0,3905 | 205,060 s | 1.025,298 ms |
| `SVR` en test completo (4.742 imgs) | 8,1344 | 11,3079 | 0,6681 | 14,1821 s | 2,9907 ms |

<p align="center">
  <img src="Entrenamiento modelo clásico/svr_vs_deepface.png" alt="Comparación de MAE y tiempo medio por imagen entre SVR y DeepFace.analyze">
</p>

*Figura 10. Comparación del error absoluto medio (MAE) y del tiempo medio por imagen entre el modelo SVR y DeepFace.analyze en la muestra de 200 imágenes.*

Al aumentar el tamaño del conjunto de entrenamiento del `SVR`, el error en el conjunto de test desciende de forma continua mientras el tiempo de ajuste crece de manera no lineal.

| Fracción de entrenamiento | Muestras de train | MAE en test (años) | RMSE en test (años) | $R^2$ | Tiempo de train | Tiempo por muestra (test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 % | 1.896 | 9,4059 | 12,8853 | 0,5691 | 0,945 s | 0,4809 ms |
| 25 % | 4.741 | 8,8351 | 12,2336 | 0,6116 | 2,241 s | 0,7438 ms |
| 50 % | 9.483 | 8,4913 | 11,7991 | 0,6387 | 8,853 s | 1,4647 ms |
| 75 % | 14.225 | 8,2637 | 11,5106 | 0,6561 | 19,226 s | 2,0644 ms |
| 100 % | 18.967 | **8,1344** | **11,3079** | **0,6681** | 33,720 s | 2,6448 ms |

<p align="center">
  <img src="Entrenamiento modelo clásico/svr_growth_curves.png" alt="Evolución del MAE en test y del tiempo de entrenamiento del SVR según el número de muestras">
</p>

*Figura 11. Evolución del MAE en test (izquierda) y del tiempo de entrenamiento del SVR (derecha) al incrementar el número de muestras de entrenamiento.*

### 7.3 Error por franja de edad y conclusiones

El desglose del error absoluto medio del `SVR` sobre las 4.742 imágenes de test muestra que el ajuste es más preciso en edades adultas jóvenes y medias, y aumenta notablemente en los extremos, en especial a partir de los 60 años.

| Rango de edad | Muestras en test | MAE (años) |
| --- | ---: | ---: |
| 0–12 | 628 | 7,521 |
| 13–17 | 181 | 9,874 |
| 18–29 | 1.602 | **5,249** |
| 30–44 | 1.145 | 6,233 |
| 45–59 | 667 | 10,519 |
| 60+ | 519 | 18,308 |

<p align="center">
  <img src="Entrenamiento modelo clásico/svr_evaluation_summary.png" alt="Edad real frente a edad predicha por SVR y MAE por rango de edad">
</p>

*Figura 12. Dispersión entre edad real y edad predicha por el SVR (izquierda) y error absoluto medio por franja de edad en el conjunto de test (derecha).*

- **Precisión numérica**: En la muestra común de 200 imágenes, el `SVR` reduce el MAE en **2,9806 años** frente a `DeepFace.analyze` (8,9944 frente a 11,9750 años) y mejora el $R^2$ de 0,3905 a 0,6267, al haberse entrenado directamente sobre la distribución de `UTKFace`.
- **Rapidez de inferencia**: En las 200 imágenes evaluadas, el `SVR` tarda **120,282 ms** por imagen frente a **1.025,298 ms** de `DeepFace.analyze` (unas 8,5 veces más rápido), y en evaluación por lotes sobre los 4.742 ejemplos de test alcanza **2,9907 ms** por imagen.
- **Comportamiento por edad**: El menor error se concentra en `18–29` (5,249 años) y `30–44` (6,233 años), mientras que `60+` alcanza un MAE de 18,308 años, reflejando tanto la menor representación de edades avanzadas como la mayor variabilidad visual del envejecimiento.

## 8. Video de demostración

Al hacer click en la siguiente imagen, se redirigirá a un video de YouTube donde se hace una demostración de la ejecución de los filtros.

[![Ver Demostración en YouTube](https://img.youtube.com/vi/GXWq7XsBbIw/maxresdefault.jpg)](https://youtu.be/GXWq7XsBbIw)
