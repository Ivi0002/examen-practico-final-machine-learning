# Reconocedor de Letras Dibujadas (Examen Final)

Este proyecto es una aplicación sencilla que aprende a **reconocer letras escritas a mano (de la A a la Z)**. Puedes dibujar una letra con el mouse en una página web y el programa adivinará qué letra escribiste.

---

## ¿Cómo funciona de forma sencilla?

1. **Aprende a leer letras**: Usa miles de ejemplos de letras escritas a mano para entrenar un cerebro artificial (modelo inteligente).
2. **Prepara tu dibujo**: Cuando dibujas una letra, el programa cambia el tamaño del dibujo a un cuadro pequeño (28x28 píxeles) y acomoda los colores para que se vea claro.
3. **Adivina la letra**: Compara lo que dibujaste con lo que aprendió y te dice qué letra es y qué tan seguro está.

---

## ¿Para qué sirve cada archivo?

* **`train_model.py`**: Es el archivo que "enseña" y entrena a la computadora a reconocer letras.
* **`preprocessing.py`**: Es el asistente que arregla y prepara las imágenes (las centra, cambia de tamaño y ajusta los colores).
* **`server.py`**: Inicia la página web donde puedes dibujar.
* **`templates/index.html`**: Es la pantalla de la página web con el cuadro para dibujar.
* **`predict_images.py`**: Revisa carpetas con imágenes guardadas y te muestra cuáles letras son.
* **`generar_word.py`**: Crea un documento de Word con los resultados y las imágenes probadas.
* **`generar_imagenes_prueba.py`**: Crea imágenes de prueba automáticas por si no tienes fotos guardadas.

---

## Pasos para usar el proyecto

### Paso 1: Instalar lo necesario
Abre la consola en la carpeta del proyecto y ejecuta:
```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Paso 2: Enseñar al programa (Entrenar)
Para crear el "cerebro" del reconocedor:
```bash
.\.venv\Scripts\python.exe train_model.py
```

### Paso 3: Abrir la página web para dibujar
Para abrir la pantalla interactiva:
```bash
.\.venv\Scripts\python.exe server.py
```
Luego entra en tu navegador de internet a esta dirección:  
👉 **http://127.0.0.1:5000**

Dibuja cualquier letra en el cuadro blanco y presiona el botón **Predecir**.

---

## Crear el documento de entregable (Word)

Si deseas generar el reporte de resultados en Word:
```bash
.\.venv\Scripts\python.exe generar_word.py
```
El archivo se guardará en la carpeta `output/predicciones.docx`.
