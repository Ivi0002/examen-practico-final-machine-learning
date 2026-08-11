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

    # 2) Redimensionar a 28x28
    img = img.resize((28, 28), Image.LANCZOS)

    arr = np.array(img, dtype=np.float32)

    # 3) Inversion de colores si es necesario.
    # EMNIST usa trazo claro (blanco) sobre fondo oscuro (negro).
    # Si la imagen tiene fondo claro (promedio alto), la invertimos.
    if arr.mean() > 127:
        arr = 255.0 - arr

    # 4) Normalizacion 0-1
    arr = arr / 255.0

    # Forma final para el modelo: (1, 28, 28, 1)
    arr = arr.reshape(1, 28, 28, 1)
    return arr


def preprocess_from_path(path: str) -> np.ndarray:
    """Carga una imagen desde disco y la preprocesa."""
    img = Image.open(path)
    return preprocess_image(img)


def label_to_letter(index: int) -> str:
    """Convierte un indice 0..25 en su letra mayuscula correspondiente."""
    return chr(ord("A") + int(index))
