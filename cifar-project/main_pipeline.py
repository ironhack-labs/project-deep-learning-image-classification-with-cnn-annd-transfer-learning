# ============================================================
# DATA PREPROCESSING - CIFAR-10
# ============================================================
# Cada bloque "# %%" es una celda si lo pegas en Jupyter/Colab

# %% [1] Imports
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras import layers

# %% [2] Cargar el dataset
# Keras ya trae CIFAR-10 integrado, no hace falta descargarlo a mano
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

print("Train:", x_train.shape, y_train.shape)
print("Test:", x_test.shape, y_test.shape)
# x_train: (50000, 32, 32, 3) -> 50000 imagenes de 32x32 RGB
# y_train: (50000, 1) -> etiquetas 0-9

# %% [3] Nombres de las clases (en orden, según la web de CIFAR-10)
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# %% [4] Normalización
# Los pixeles vienen en 0-255 (uint8). Los pasamos a float32 en rango 0-1
# para que la red entrene mejor (gradientes más estables)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Aplanar las etiquetas de (N,1) a (N,) - es más cómodo para plots y métricas
y_train = y_train.flatten()
y_test = y_test.flatten()

# %% [5] Resizing (solo necesario si luego usas transfer learning)
# CIFAR-10 ya viene en 32x32, pero VGG16/ResNet50/InceptionV3 esperan
# imágenes más grandes (mínimo 32x32 técnicamente, pero recomendado 96-224px).
# Esta función la usarás más adelante, en el notebook de transfer learning:

def resize_images(images, target_size=(96, 96)):
    return tf.image.resize(images, target_size).numpy()

# Ejemplo (no lo ejecutes todavía si tu CNN custom usa 32x32 directo):
# x_train_resized = resize_images(x_train, (96, 96))

# %% [6] Data Augmentation
# Se aplica solo a train, nunca a test/val, y solo durante el entrenamiento.
# Con capas de Keras (se integran directo en el modelo o en el pipeline tf.data):
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
])

# Uso típico dentro de un modelo:
#   inputs = tf.keras.Input(shape=(32,32,3))
#   x = data_augmentation(inputs)
#   ...resto del modelo

# %% [7] Visualización: muestra de imágenes con sus etiquetas
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_train[i])
    plt.xlabel(class_names[y_train[i]])
plt.suptitle("Muestra de imágenes de entrenamiento - CIFAR-10")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=150)
plt.show()

# %% [8] Visualización: distribución de clases (train vs test)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

train_counts = np.bincount(y_train)
test_counts = np.bincount(y_test)

axes[0].bar(class_names, train_counts, color='steelblue')
axes[0].set_title("Distribución de clases - Train")
axes[0].tick_params(axis='x', rotation=45)

axes[1].bar(class_names, test_counts, color='indianred')
axes[1].set_title("Distribución de clases - Test")
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()

# %% [9] Visualización: efecto del data augmentation
# Coge una imagen y muestra varias versiones "augmentadas"
sample_img = tf.expand_dims(x_train[3], 0)  # añade dimensión de batch

plt.figure(figsize=(10, 4))
plt.subplot(1, 5, 1)
plt.imshow(x_train[3])
plt.title("Original")
plt.axis('off')

for i in range(4):
    augmented = data_augmentation(sample_img, training=True)
    plt.subplot(1, 5, i + 2)
    plt.imshow(augmented[0])
    plt.title(f"Aug {i+1}")
    plt.axis('off')

plt.suptitle(f"Data augmentation - Clase: {class_names[y_train[3]]}")
plt.tight_layout()
plt.savefig("augmentation_example.png", dpi=150)
plt.show()

# %% [10] Split de validación (opcional pero recomendable)
# Si quieres separar un set de validación del train para monitorizar overfitting:
val_split = 0.1
n_val = int(len(x_train) * val_split)

x_val, y_val = x_train[:n_val], y_train[:n_val]
x_train_final, y_train_final = x_train[n_val:], y_train[n_val:]

print(f"Train final: {x_train_final.shape[0]} imágenes")
print(f"Validación: {x_val.shape[0]} imágenes")
print(f"Test: {x_test.shape[0]} imágenes")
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
# ============================================================
# MODEL TRAINING - CNN CUSTOM
# ============================================================
# Requiere haber corrido antes 01_data_preprocessing.py y 02_cnn_model.py
# (necesitas: x_train, y_train, x_val, y_val, x_test, y_test, model, data_augmentation)

# %% [1] Imports
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# %% [2] Callbacks

# Early stopping: para el entrenamiento si val_loss deja de mejorar,
# y restaura los pesos de la mejor época (evita quedarte con overfitting)
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,             # nº de épocas sin mejora antes de parar
    restore_best_weights=True,
    verbose=1
)

# Reduce el learning rate cuando el modelo se estanca
# (ayuda a afinar cuando ya no puede mejorar con el LR actual)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,             # reduce el LR a la mitad
    patience=4,
    min_lr=1e-6,
    verbose=1
)

# Guarda el mejor modelo en disco durante el entrenamiento
checkpoint = ModelCheckpoint(
    'best_cnn_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

callbacks = [early_stop, reduce_lr, checkpoint]

# %% [3] Entrenamiento CON data augmentation (recomendado)
# Usamos el pipeline de augmentation definido en el preprocesamiento,
# aplicado en tiempo real solo al batch de train

batch_size = 64
epochs = 50  # con early stopping no pasa nada si pones un número alto

# Creamos un dataset de tf.data para aplicar augmentation en cada batch
import tensorflow as tf

train_ds = tf.data.Dataset.from_tensor_slices((x_train_final, y_train_final))
train_ds = train_ds.shuffle(10000).batch(batch_size)
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                         num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=callbacks
)

# %% [4] Visualizar curvas de entrenamiento (accuracy y loss)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train')
axes[0].plot(history.history['val_accuracy'], label='Validación')
axes[0].set_title('Accuracy por época')
axes[0].set_xlabel('Época')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train')
axes[1].plot(history.history['val_loss'], label='Validación')
axes[1].set_title('Loss por época')
axes[1].set_xlabel('Época')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('cnn_training_curves.png', dpi=150)
plt.show()

# %% [5] Cuántas épocas entrenó realmente (por el early stopping)
print(f"Entrenamiento detenido en la época: {len(history.history['loss'])}")

# %% [6] Evaluación final en el set de test
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=1)
print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")
