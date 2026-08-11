"""
predict_images.py
=================
Usa el modelo entrenado para predecir letras de imagenes propias
colocadas en la carpeta 'my_images/' (Puntos 5 y 6).

Convencion de nombres para etiqueta real:
  El nombre del archivo debe empezar con la letra real, por ejemplo:
    A.png, B_prueba.jpg, letra_C.png -> se toma la primera letra A-Z
  Si no se detecta, la etiqueta real se marca como '?'.

Para cada imagen muestra y guarda:
  - Imagen procesada
  - Etiqueta real
  - Etiqueta predicha
  - Probabilidad de la prediccion

Genera una figura en output/predicciones.png
"""

import os
import re
import glob
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import preprocess_from_path, label_to_letter

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, "model", "emnist_model.keras")
IMAGES_DIR = os.path.join(BASE, "my_images")
OUTPUT_DIR = os.path.join(BASE, "output")


def infer_true_label(filename: str) -> str:
    """Extrae la primera letra A-Z del nombre del archivo como etiqueta real."""
    name = os.path.basename(filename).upper()
    m = re.search(r"[A-Z]", name)
    return m.group(0) if m else "?"


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            "No se encontro el modelo. Ejecuta primero: python train_model.py"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    paths = sorted(
        glob.glob(os.path.join(IMAGES_DIR, "*.png"))
        + glob.glob(os.path.join(IMAGES_DIR, "*.jpg"))
        + glob.glob(os.path.join(IMAGES_DIR, "*.jpeg"))
    )
    if not paths:
        raise SystemExit(
            f"No hay imagenes en {IMAGES_DIR}. Coloca archivos .png/.jpg alli."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    n = len(paths)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    print(f"{'Archivo':<20}{'Real':<6}{'Pred':<6}{'Prob':<8}")
    print("-" * 40)

    for i, path in enumerate(paths):
        arr = preprocess_from_path(path)
        probs = model.predict(arr, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_letter = label_to_letter(pred_idx)
        prob = float(probs[pred_idx])
        true_letter = infer_true_label(path)

        print(f"{os.path.basename(path):<20}{true_letter:<6}{pred_letter:<6}{prob*100:>5.1f}%")

        ax = axes[i]
        ax.imshow(arr.reshape(28, 28), cmap="gray")
        ax.set_title(
            f"Real: {true_letter}  Pred: {pred_letter}\nProb: {prob*100:.1f}%",
            fontsize=10,
        )
        ax.axis("off")

    # apaga ejes sobrantes
    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "predicciones.png")
    fig.savefig(out_path, dpi=120)
    print(f"\n>> Figura guardada en: {out_path}")


if __name__ == "__main__":
    main()
