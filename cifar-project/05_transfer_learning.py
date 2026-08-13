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
    epochs=15,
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
