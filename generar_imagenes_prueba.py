"""
generar_imagenes_prueba.py
=================
Utilidad opcional: genera algunas imagenes de letras en my_images/
usando una fuente del sistema, para poder probar predict_images.py
y generar_word.py sin tener que dibujar/escanear letras a mano.

Ejecutar:  python generar_imagenes_prueba.py
"""

import os
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(__file__)
IMAGES_DIR = os.path.join(BASE, "my_images")

LETTERS = [chr(i) for i in range(ord("A"), ord("Z") + 1)]


def find_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    font = find_font(180)

    for letter in LETTERS:
        # Fondo blanco, letra negra (el preprocesamiento invertira)
        img = Image.new("L", (280, 280), color=255)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), letter, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = (280 - w) / 2 - bbox[0]
        y = (280 - h) / 2 - bbox[1]
        draw.text((x, y), letter, fill=0, font=font)

        path = os.path.join(IMAGES_DIR, f"{letter}.png")
        img.save(path)
        print(f"Creada: {path}")


if __name__ == "__main__":
    main()
