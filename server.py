"""
server.py
=================
Servidor Flask que (Puntos 7 y 8):
- Sirve una pagina HTML con un recuadro (canvas) para dibujar una letra.
- Recibe la imagen dibujada, la preprocesa y predice la letra usando
  el modelo previamente entrenado.

Ejecutar:  python server.py
Abrir:     http://127.0.0.1:5000
"""

import os
import io
import base64
import numpy as np
import tensorflow as tf
# pyrefly: ignore [missing-import]
from flask import Flask, request, jsonify, render_template
from PIL import Image

from preprocessing import preprocess_image, label_to_letter

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, "model", "emnist_model.keras")

app = Flask(__name__)

# Carga perezosa del modelo (solo una vez).
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "Modelo no encontrado. Ejecuta primero: python train_model.py"
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Recibe {'image': 'data:image/png;base64,...'} y devuelve la prediccion."""
    data = request.get_json(silent=True) or {}
    image_data = data.get("image", "")

    if not image_data:
        return jsonify({"error": "No se recibio imagen"}), 400

    # Quita el prefijo data URL si viene incluido.
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        raw = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(raw))
    except Exception as e:
        return jsonify({"error": f"Imagen invalida: {e}"}), 400

    # El canvas usa fondo blanco con trazo negro; el preprocesamiento
    # se encarga de invertir para coincidir con EMNIST.
    arr = preprocess_image(img)

    model = get_model()
    probs = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    # Top-3 para mostrar alternativas.
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        {"letra": label_to_letter(int(i)), "prob": round(float(probs[i]) * 100, 2)}
        for i in top3_idx
    ]

    return jsonify({
        "letra": label_to_letter(pred_idx),
        "probabilidad": round(float(probs[pred_idx]) * 100, 2),
        "top3": top3,
    })


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
