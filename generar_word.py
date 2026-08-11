"""
generar_word.py
=================
Genera un documento Word (predicciones.docx) que muestra, para cada
imagen propia, la imagen procesada junto con su etiqueta real, la
etiqueta predicha y la probabilidad (entregable requerido).

Debe ejecutarse DESPUES de haber entrenado el modelo:
    1) python train_model.py
    2) coloca imagenes en my_images/
    3) python generar_word.py

Genera: output/predicciones.docx
"""

import os
import re
import glob
import io
import numpy as np
import tensorflow as tf
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from preprocessing import preprocess_from_path, label_to_letter

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, "model", "emnist_model.keras")
IMAGES_DIR = os.path.join(BASE, "my_images")
OUTPUT_DIR = os.path.join(BASE, "output")
DOC_PATH = os.path.join(OUTPUT_DIR, "predicciones.docx")


def infer_true_label(filename: str) -> str:
    name = os.path.basename(filename).upper()
    m = re.search(r"[A-Z]", name)
    return m.group(0) if m else "?"


def array_to_png_bytes(arr28: np.ndarray, scale: int = 6) -> io.BytesIO:
    """Convierte un array 28x28 (0-1) en un PNG ampliado para el documento."""
    img = (arr28 * 255).astype(np.uint8)
    pil = Image.fromarray(img, mode="L").resize(
        (28 * scale, 28 * scale), Image.NEAREST
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    return buf


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("Entrena el modelo primero: python train_model.py")

    paths = sorted(
        glob.glob(os.path.join(IMAGES_DIR, "*.png"))
        + glob.glob(os.path.join(IMAGES_DIR, "*.jpg"))
        + glob.glob(os.path.join(IMAGES_DIR, "*.jpeg"))
    )
    if not paths:
        raise SystemExit(f"No hay imagenes en {IMAGES_DIR}.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = tf.keras.models.load_model(MODEL_PATH)

    doc = Document()

    # Titulo
    title = doc.add_heading("Reconocimiento de Letras con EMNIST", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph(
        "Resultados de la prediccion del modelo entrenado sobre imagenes "
        "propias. Para cada imagen se muestra la version procesada (28x28, "
        "escala de grises, normalizada e invertida al formato EMNIST), la "
        "etiqueta real, la etiqueta predicha y la probabilidad asociada."
    )
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Tabla de resultados
    table = doc.add_table(rows=1, cols=4)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    hdr[0].text = "Imagen procesada"
    hdr[1].text = "Etiqueta real"
    hdr[2].text = "Etiqueta predicha"
    hdr[3].text = "Probabilidad"

    correct = 0
    for path in paths:
        arr = preprocess_from_path(path)
        probs = model.predict(arr, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_letter = label_to_letter(pred_idx)
        prob = float(probs[pred_idx]) * 100
        true_letter = infer_true_label(path)
        if true_letter == pred_letter:
            correct += 1

        row = table.add_row().cells

        # Imagen
        img_buf = array_to_png_bytes(arr.reshape(28, 28))
        run = row[0].paragraphs[0].add_run()
        run.add_picture(img_buf, width=Inches(1.0))
        row[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

        row[1].text = true_letter
        row[2].text = pred_letter
        row[3].text = f"{prob:.2f}%"

        for c in (row[1], row[2], row[3]):
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Resumen
    total = len(paths)
    acc = (correct / total * 100) if total else 0
    doc.add_paragraph()
    summ = doc.add_paragraph()
    r = summ.add_run(
        f"Aciertos: {correct} de {total}  ({acc:.1f}% de precision en las "
        f"imagenes propias)."
    )
    r.bold = True

    doc.save(DOC_PATH)
    print(f">> Documento Word guardado en: {DOC_PATH}")


if __name__ == "__main__":
    main()
