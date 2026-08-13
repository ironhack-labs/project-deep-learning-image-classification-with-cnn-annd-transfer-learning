# ============================================================
# MODEL ARCHITECTURE - CNN CUSTOM (desde cero)
# ============================================================
# Requiere haber corrido antes 01_data_preprocessing.py
# (o pega las celdas de carga/normalización antes de esto)

# %% [1] Imports
import tensorflow as tf
from tensorflow.keras import layers, models

# %% [2] Definir la arquitectura
def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # --- Bloque 1 ---
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),   # 32x32 -> 16x16
        layers.Dropout(0.25),

        # --- Bloque 2 ---
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),   # 16x16 -> 8x8
        layers.Dropout(0.25),

        # --- Bloque 3 ---
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),   # 8x8 -> 4x4
        layers.Dropout(0.25),

        # --- Clasificador (fully connected) ---
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')  # 10 clases CIFAR-10
    ])
    return model

# %% [3] Instanciar el modelo
model = build_cnn(input_shape=(32, 32, 3), num_classes=10)

# %% [4] Compilar
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # porque y_train son enteros (0-9), no one-hot
    metrics=['accuracy']
)

# %% [5] Ver el resumen de la arquitectura
model.summary()

# %% [6] (Opcional) Visualizar la arquitectura como diagrama
# Requiere: pip install pydot y tener Graphviz instalado en el sistema
try:
    tf.keras.utils.plot_model(
        model,
        to_file='cnn_architecture.png',
        show_shapes=True,
        show_layer_names=True
    )
    print("Diagrama guardado en cnn_architecture.png")
except Exception as e:
    print("No se pudo generar el diagrama (falta pydot/graphviz):", e)
