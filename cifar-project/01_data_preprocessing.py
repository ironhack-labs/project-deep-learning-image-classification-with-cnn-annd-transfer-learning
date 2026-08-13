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
