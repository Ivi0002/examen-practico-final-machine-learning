"""
preprocessing.py
=================
Funciones de preprocesamiento para imagenes propias (Punto 4).

Incluye:
- Conversion a escala de grises.
- Redimensionamiento a 28x28.
- Normalizacion de pixeles (0-1).
- Inversion de colores si es necesario para coincidir con EMNIST
  (EMNIST = trazo blanco sobre fondo negro).
"""

import numpy as np
from PIL import Image, ImageOps


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Recibe una imagen PIL y devuelve un array (1, 28, 28, 1) listo
    para el modelo.
    """
    # 1) Escala de grises
    img = img.convert("L")
    arr = np.array(img, dtype=np.float32)

    # 2) Inversión de colores si es necesario (trazo blanco sobre fondo negro)
    if arr.mean() > 127:
        arr = 255.0 - arr

    # 3) Recorte (Bounding Box) del trazo activo
    coords = np.argwhere(arr > 30)  # Umbral para detectar trazo
    if coords.size > 0:
        ymin, xmin = coords.min(axis=0)
        ymax, xmax = coords.max(axis=0)
        # Extraer región de interés
        crop = arr[ymin:ymax+1, xmin:xmax+1]
        
        # Crear imagen cuadrada manteniendo la relación de aspecto
        h, w = crop.shape
        max_dim = max(h, w)
        pad_h = (max_dim - h) // 2
        pad_w = (max_dim - w) // 2
        
        square_crop = np.pad(crop, ((pad_h, max_dim - h - pad_h), (pad_w, max_dim - w - pad_w)), mode='constant', constant_values=0)
        
        # Convertir a PIL y agregar margen/padding alrededor (del 20% como EMNIST/MNIST)
        pil_crop = Image.fromarray(square_crop.astype(np.uint8))
        margin = int(max_dim * 0.25)
        padded = ImageOps.expand(pil_crop, border=margin, fill=0)
        img = padded.resize((28, 28), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)
    else:
        img = img.resize((28, 28), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)

    # 4) Normalización 0-1 y orientación compatible con EMNIST
    arr = arr / 255.0

    # EMNIST almacena internamente las imágenes transpuestas (intercambiando ejes x/y).
    # Aplicamos la transposición en la entrada para mantener la congruencia espacial.
    arr = np.transpose(arr)

    # Forma final para el modelo: (1, 28, 28, 1)
    return arr.reshape(1, 28, 28, 1)


def preprocess_from_path(path: str) -> np.ndarray:
    """Carga una imagen desde disco y la preprocesa."""
    img = Image.open(path)
    return preprocess_image(img)


def label_to_letter(index: int) -> str:
    """Convierte un indice 0..25 en su letra mayuscula correspondiente."""
    return chr(ord("A") + int(index))
