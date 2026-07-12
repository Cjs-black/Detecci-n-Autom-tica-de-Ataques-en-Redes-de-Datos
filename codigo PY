import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ====================== CONFIGURACIÓN DE EFICIENCIA ======================
# Mixed Precision (acelera ~1.5-2x en GPUs modernas)
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Configuración para reproducibilidad
tf.random.set_seed(42)
np.random.seed(42)

# ====================== 1. CARGA DE DATOS (con caché) ======================
col_names = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes',
             'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
             'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
             'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
             'num_access_files', 'num_outbound_cmds', 'is_host_login',
             'is_guest_login', 'count', 'srv_count', 'serror_rate',
             'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
             'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
             'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
             'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
             'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
             'dst_host_srv_rerror_rate', 'label', 'difficulty']

url_train = 'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt'
local_file = 'KDDTrain+.csv'

print("Cargando dataset...")
if not os.path.exists(local_file):
    df = pd.read_csv(url_train, names=col_names, header=None)
    df.to_csv(local_file, index=False)
    print("Dataset descargado y guardado localmente.")
else:
    df = pd.read_csv(local_file)
    print("Dataset cargado desde archivo local.")

df.drop('difficulty', axis=1, inplace=True)

# ====================== 2. PREPROCESAMIENTO ======================
print("Preprocesando datos...")
df = pd.get_dummies(df, columns=['protocol_type', 'service', 'flag'], dtype='float32')

# Etiqueta binaria
df['label'] = (df['label'] != 'normal').astype('int32')

y = df['label'].values
X = df.drop('label', axis=1).values.astype('float32')

# Escalado
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# División estratificada
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20,
                                                  stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125,
                                                  stratify=y_temp, random_state=42)

# ====================== 3. PIPELINE tf.data (MUY IMPORTANTE) ======================
BATCH_SIZE = 512  # Más grande = mejor uso de GPU

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)) \
    .shuffle(100000, seed=42) \
    .batch(BATCH_SIZE) \
    .prefetch(tf.data.AUTOTUNE) \
    .cache()

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)) \
    .batch(BATCH_SIZE) \
    .prefetch(tf.data.AUTOTUNE) \
    .cache()

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)) \
    .batch(BATCH_SIZE) \
    .prefetch(tf.data.AUTOTUNE)

# ====================== 4. MODELO ======================
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32')  # Forzar float32 en salida
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ====================== 5. ENTRENAMIENTO ======================
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12,
                                     restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                         patience=5, min_lr=1e-6, verbose=1)
]

print("\nIniciando entrenamiento...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    callbacks=callbacks,
    verbose=1
)

# ====================== 6. EVALUACIÓN ======================
print("\n=== RESULTADOS ===")
y_pred_prob = model.predict(test_ds, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Ataque'], digits=4))

cm = confusion_matrix(y_test, y_pred)
print("\nMatriz de Confusión:")
print(f"TN (Normal correcta): {cm[0][0]}")
print(f"FP (Falso Ataque):    {cm[0][1]}")
print(f"FN (Falso Normal):    {cm[1][0]}")
print(f"TP (Ataque correcto): {cm[1][1]}")

FPR = cm[0][1] / (cm[0][0] + cm[0][1])
print(f"\nTasa de Falsos Positivos (FPR): {FPR*100:.2f}%")

# ====================== 7. GRÁFICA ======================
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Entrenamiento', color='darkblue')
plt.plot(history.history['val_accuracy'], label='Validación', color='crimson', linestyle='--')
plt.title('Curva de Exactitud durante el Entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Exactitud')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
