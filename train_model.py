"""
train_model.py
=================
Entrena una red neuronal con el conjunto de datos EMNIST (split 'letters')
para reconocer letras manuscritas (A-Z).

Requisitos cubiertos:
- Punto 1: Usa el dataset EMNIST para entrenar.
- Punto 2: Red neuronal con capa de entrada, >=2 capas ocultas y capa de salida.
- Punto 3: Entrena y evalua con el conjunto de prueba de EMNIST.

Ejecutar:  python train_model.py
Genera:    model/emnist_model.keras
"""

import os
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "emnist_model.keras")

# EMNIST 'letters' tiene 26 clases (a-z), pero las etiquetas vienen 1..26.
# Restamos 1 para trabajar con 0..25.
NUM_CLASSES = 26


def preprocess(image, label):
    """Normaliza la imagen y ajusta la etiqueta.

    Las imagenes de EMNIST vienen rotadas/espejadas respecto a como las
    dibujariamos normalmente. Aplicamos transpose para orientarlas
    correctamente (formato "carta" legible).
    """
    image = tf.cast(image, tf.float32) / 255.0
    # EMNIST viene transpuesto: corregimos la orientacion.
    image = tf.image.transpose(image)
    image = tf.image.flip_left_right(image)
    # etiquetas 1..26 -> 0..25
    label = label - 1
    return image, label


def build_model():
    """Construye la red neuronal densa.

    - Capa de entrada:  Flatten (28x28 -> 784)
    - Capa oculta 1:    Dense(256, relu)
    - Capa oculta 2:    Dense(128, relu)
    - (extra) Dropout para regularizar
    - Capa de salida:   Dense(26, softmax)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Flatten(),                 # capa de entrada
        tf.keras.layers.Dense(256, activation="relu"),   # capa oculta 1
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),   # capa oculta 2
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),  # salida
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main(epochs=8, batch_size=128):
    print(">> Cargando EMNIST (split 'letters')...")
    (ds_train, ds_test), ds_info = tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
    )

    ds_train = (
        ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .shuffle(10000)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    ds_test = (
        ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model()
    model.summary()

    print(">> Entrenando modelo...")
    model.fit(ds_train, epochs=epochs, validation_data=ds_test)

    print(">> Evaluando con el conjunto de prueba...")
    loss, acc = model.evaluate(ds_test)
    print(f">> Precision en test: {acc:.4f}  |  Perdida: {loss:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f">> Modelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()
