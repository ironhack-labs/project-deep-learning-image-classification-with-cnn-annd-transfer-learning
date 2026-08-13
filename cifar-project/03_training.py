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
