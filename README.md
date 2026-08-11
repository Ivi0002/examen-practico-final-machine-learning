# Reconocedor de Letras con EMNIST

Aplicación en Python que entrena una red neuronal con el conjunto de datos
**EMNIST** (split `letters`, A–Z) usando TensorFlow/Keras, y permite predecir
letras a partir de imágenes propias o dibujadas en el navegador.

Proyecto de examen final. Cumple los 8 requisitos y ambos entregables.

## Estructura

```
emnist_app/
├── train_model.py              # 1-3: entrena la red y evalúa con test de EMNIST
├── preprocessing.py            # 4: escala de grises, resize 28x28, normalización, inversión
├── predict_images.py           # 5-6: predice imágenes propias y muestra resultados
├── server.py                   # 7-8: servidor Flask + endpoint de predicción
├── templates/index.html        # 7: página con recuadro (canvas) para dibujar la letra
├── generar_word.py             # entregable: documento Word con las predicciones
├── generar_imagenes_prueba.py  # utilidad opcional para crear imágenes de prueba
├── requirements.txt
├── my_images/                  # coloca aquí tus imágenes (nombre = letra real, ej. A.png)
├── model/                      # se guarda aquí el modelo entrenado
└── output/                     # figuras y documento Word generados
```

## Instalación

```bash
python -m venv venv
source venv/bin/activate        # en Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

### 1. Entrenar el modelo (requiere descargar EMNIST la primera vez)

```bash
python train_model.py
```

Descarga EMNIST, entrena la red (Flatten → Dense 256 → Dense 128 → Dense 26)
y guarda `model/emnist_model.keras`. Al final imprime la precisión sobre el
conjunto de prueba.

### 2. Predecir imágenes propias

Coloca imágenes en `my_images/`. **El nombre del archivo debe empezar con la
letra real** (ej. `A.png`, `letra_B.jpg`) para poder mostrar la etiqueta real.

Si no tienes imágenes a mano, genera unas de prueba:

```bash
python generar_imagenes_prueba.py
```

Luego:

```bash
python predict_images.py     # imprime resultados y guarda output/predicciones.png
```

### 3. Generar el documento Word (entregable)

```bash
python generar_word.py       # crea output/predicciones.docx
```

### 4. Servidor web con recuadro para dibujar

```bash
python server.py
```

Abre <http://127.0.0.1:5000>, dibuja una letra en el recuadro y presiona
**Predecir**. El servidor procesa la imagen y devuelve la letra predicha con
su probabilidad.

## Notas sobre EMNIST

- Se usa el split `letters` (26 clases, A–Z). Las etiquetas vienen 1..26 y se
  ajustan a 0..25.
- Las imágenes de EMNIST vienen transpuestas/espejadas; el preprocesamiento de
  entrenamiento las reorienta.
- El formato EMNIST es **trazo blanco sobre fondo negro**; el preprocesamiento
  de imágenes propias invierte los colores automáticamente cuando detecta fondo
  claro.
```
