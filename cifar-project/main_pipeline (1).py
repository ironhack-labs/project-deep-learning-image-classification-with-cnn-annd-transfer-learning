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
# ============================================================
# MODEL EVALUATION
# ============================================================
# Requiere haber corrido antes el pipeline completo (main_pipeline.py)
# Necesita: model (ya entrenado), x_val, y_val, x_test, y_test, class_names

# %% [1] Imports
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# %% [2] Predicciones sobre el set de validación
# (el enunciado pide evaluar sobre un set de validación separado)
y_val_pred_probs = model.predict(x_val)
y_val_pred = np.argmax(y_val_pred_probs, axis=1)  # de probabilidades a clase predicha

# %% [3] Métricas globales
accuracy = accuracy_score(y_val, y_val_pred)

# average='macro' -> trata todas las clases por igual (bueno si las clases están balanceadas,
# que es el caso en CIFAR-10: 5000 imágenes por clase)
precision = precision_score(y_val, y_val_pred, average='macro')
recall = recall_score(y_val, y_val_pred, average='macro')
f1 = f1_score(y_val, y_val_pred, average='macro')

print("=== Métricas en el set de VALIDACIÓN ===")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# %% [4] Reporte detallado por clase
print("\n=== Classification Report (por clase) ===")
print(classification_report(y_val, y_val_pred, target_names=class_names))

# %% [5] Matriz de confusión
cm = confusion_matrix(y_val, y_val_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Matriz de Confusión - Set de Validación')
plt.xlabel('Predicción')
plt.ylabel('Etiqueta real')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# %% [6] Matriz de confusión normalizada (más fácil de leer en %)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(10, 8))
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Matriz de Confusión Normalizada (% por clase real)')
plt.xlabel('Predicción')
plt.ylabel('Etiqueta real')
plt.tight_layout()
plt.savefig('confusion_matrix_normalized.png', dpi=150)
plt.show()

# %% [7] (Opcional) Repetir la evaluación sobre el set de TEST
# El enunciado pide validación, pero es buena práctica reportar también test
y_test_pred = np.argmax(model.predict(x_test), axis=1)

print("\n=== Métricas en el set de TEST ===")
print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred, average='macro'):.4f}")
print(f"Recall:    {recall_score(y_test, y_test_pred, average='macro'):.4f}")
print(f"F1-score:  {f1_score(y_test, y_test_pred, average='macro'):.4f}")

# %% [8] Identificar las clases con peor rendimiento
# Útil para la sección de discusión/análisis del informe
per_class_f1 = f1_score(y_val, y_val_pred, average=None)
worst_classes = np.argsort(per_class_f1)[:3]

print("\n=== Clases con peor F1-score (posibles confusiones) ===")
for idx in worst_classes:
    print(f"{class_names[idx]}: F1 = {per_class_f1[idx]:.4f}")
# ============================================================
# TRANSFER LEARNING - VGG16 y ResNet50
# ============================================================
# Requiere haber corrido antes el pipeline de preprocesamiento
# (necesita: x_train_final, y_train_final, x_val, y_val, x_test, y_test, class_names)
#
# IMPORTANTE: no convertimos todo el dataset a 224x224 de golpe
# (ocuparía decenas de GB en RAM). En su lugar, usamos tf.data
# para redimensionar "on the fly", imagen por imagen, según se
# van consumiendo en el entrenamiento.

# %% [1] Imports
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

IMG_SIZE = 96   # compromiso entre calidad y velocidad (mínimo real para VGG16/ResNet50 es 32,
                # pero rendimiento mucho mejor a partir de 96-128px)
BATCH_SIZE = 32

# %% [2] Función genérica para construir un pipeline tf.data con resize + preprocess
def make_dataset(x, y, preprocess_fn, img_size=IMG_SIZE, batch_size=BATCH_SIZE,
                  shuffle=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(10000)

    def _prep(img, label):
        img = tf.image.resize(img, (img_size, img_size))
        if augment:
            img = tf.image.random_flip_left_right(img)
        # Ojo: preprocess_fn de Keras espera valores 0-255, no 0-1
        img = img * 255.0
        img = preprocess_fn(img)
        return img, label

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# %% [3] Función genérica para construir un modelo de transfer learning
def build_transfer_model(base_model_class, preprocess_fn, img_size=IMG_SIZE, num_classes=10):
    base_model = base_model_class(
        weights='imagenet',
        include_top=False,               # quitamos el clasificador original (1000 clases ImageNet)
        input_shape=(img_size, img_size, 3)
    )
    base_model.trainable = False          # congelamos: feature extraction, no reentrenamos ImageNet

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model, base_model

# %% [4] Callbacks compartidos
def get_callbacks():
    return [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

# %% [5] ============ MODELO 1: VGG16 ============
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess

train_ds_vgg = make_dataset(x_train_final, y_train_final, vgg_preprocess, shuffle=True, augment=True)
val_ds_vgg = make_dataset(x_val, y_val, vgg_preprocess)
test_ds_vgg = make_dataset(x_test, y_test, vgg_preprocess)

vgg_model, vgg_base = build_transfer_model(VGG16, vgg_preprocess)
vgg_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
vgg_model.summary()

# %% [6] Entrenar VGG16 (fase 1: solo el clasificador nuevo, base congelada)
history_vgg = vgg_model.fit(
    train_ds_vgg,
    validation_data=val_ds_vgg,
    epochs=5,
    callbacks=get_callbacks()
)

# %% [7] (Opcional) Fine-tuning: descongelar las últimas capas de VGG16
vgg_base.trainable = True
for layer in vgg_base.layers[:-4]:   # congela todas menos las últimas 4 capas
    layer.trainable = False

vgg_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # LR muy bajo para no destrozar los pesos
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_vgg_ft = vgg_model.fit(
    train_ds_vgg,
    validation_data=val_ds_vgg,
    epochs=10,
    callbacks=get_callbacks()
)

# %% [8] ============ MODELO 2: ResNet50 ============
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

train_ds_resnet = make_dataset(x_train_final, y_train_final, resnet_preprocess, shuffle=True, augment=True)
val_ds_resnet = make_dataset(x_val, y_val, resnet_preprocess)
test_ds_resnet = make_dataset(x_test, y_test, resnet_preprocess)

resnet_model, resnet_base = build_transfer_model(ResNet50, resnet_preprocess)
resnet_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
resnet_model.summary()

# %% [9] Entrenar ResNet50 (feature extraction)
history_resnet = resnet_model.fit(
    train_ds_resnet,
    validation_data=val_ds_resnet,
    epochs=15,
    callbacks=get_callbacks()
)

# %% [10] (Opcional) Fine-tuning ResNet50
resnet_base.trainable = True
for layer in resnet_base.layers[:-10]:
    layer.trainable = False

resnet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_resnet_ft = resnet_model.fit(
    train_ds_resnet,
    validation_data=val_ds_resnet,
    epochs=10,
    callbacks=get_callbacks()
)

# %% [11] Función de evaluación reutilizable (misma lógica que con la CNN custom)
def evaluate_model(model, test_ds, y_true, model_name):
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')

    print(f"\n=== {model_name} ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    return {'model': model_name, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}, y_pred

# %% [12] Evaluar ambos modelos en test
results_vgg, y_pred_vgg = evaluate_model(vgg_model, test_ds_vgg, y_test, "VGG16 (Transfer Learning)")
results_resnet, y_pred_resnet = evaluate_model(resnet_model, test_ds_resnet, y_test, "ResNet50 (Transfer Learning)")

# %% [13] Comparación: CNN custom vs VGG16 vs ResNet50
# (usa test_acc de tu CNN custom, calculado en 04_evaluation.py)
comparison = {
    'CNN Custom': test_acc,               # variable ya calculada en la evaluación de la CNN propia
    'VGG16': results_vgg['accuracy'],
    'ResNet50': results_resnet['accuracy']
}

plt.figure(figsize=(8, 5))
plt.bar(comparison.keys(), comparison.values(), color=['steelblue', 'indianred', 'seagreen'])
plt.title('Comparación de Accuracy en Test')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, (k, v) in enumerate(comparison.items()):
    plt.text(i, v + 0.02, f"{v:.3f}", ha='center')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

# %% [14] Matriz de confusión del mejor modelo de transfer learning
best_name = max([results_vgg, results_resnet], key=lambda r: r['accuracy'])['model']
best_pred = y_pred_vgg if best_name == results_vgg['model'] else y_pred_resnet

cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names)
plt.title(f'Matriz de Confusión - {best_name} (Test)')
plt.xlabel('Predicción')
plt.ylabel('Etiqueta real')
plt.tight_layout()
plt.savefig('confusion_matrix_transfer.png', dpi=150)
plt.show()

print(f"\nMejor modelo de transfer learning: {best_name}")
