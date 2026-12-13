# Detección Automática de Ataques en Redes de Datos (MLP)

Modelo de **Red Neuronal Artificial (Perceptrón Multicapa - MLP)** en Python para la detección automática de intrusiones en redes de datos usando el dataset **NSL-KDD**.

- **Google Colab:** [Abrir notebook](https://colab.research.google.com/drive/1wNMSUqpfb3BsWeAl1zi3QdQZ6P4R7yNR?usp=sharing)

## Pipeline implementado (`deteccion_intrusiones.py`)
- Descarga y preprocesamiento del dataset **NSL-KDD** (`KDDTrain+.txt`).
- Codificación *one-hot* de variables categóricas (`protocol_type`, `service`, `flag`) y normalización con `MinMaxScaler`.
- División estratificada en conjuntos de entrenamiento, validación y prueba.
- Arquitectura MLP de 4 capas (`128 → 64 → 32 → 1` sigmoide) con `BatchNormalization`, `Dropout`, `EarlyStopping` y `ReduceLROnPlateau`.
- Evaluación con `classification_report`, matriz de confusión, tasa de falsos positivos (FPR) y curvas de precisión.

## Stack
- Python 3, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib
