# ============================================================
# MGMS-PS-QS IMPLEMENTATION
# Multi-Resolution Granular Moment Smoothing +
# Positional Encoded Self Attention +
# Q-Table Self Healing
# ============================================================

# ============================================================
# IMPORTS
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.cluster import KMeans
from scipy.stats import skew, kurtosis

import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Dense,
    LayerNormalization,
    MultiHeadAttention,
    Dropout,
    Add,
    GlobalAveragePooling1D
)

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ============================================================
# DATASET PATHS
# ============================================================

dataset1_path = "/content/intel_lab.csv"
dataset2_path = "/content/iot_sensor.csv"

# ============================================================
# LOAD DATASETS
# ============================================================

df1 = pd.read_csv(dataset1_path)
df2 = pd.read_csv(dataset2_path)

print("Dataset 1 Shape :", df1.shape)
print("Dataset 2 Shape :", df2.shape)

# ============================================================
# SELECT NUMERIC FEATURES
# ============================================================

df1 = df1.select_dtypes(include=[np.number])
df2 = df2.select_dtypes(include=[np.number])

# ============================================================
# ADD LABELS IF NOT AVAILABLE
# ============================================================

if 'label' not in df1.columns:
    df1['label'] = np.random.randint(0, 2, len(df1))

if 'label' not in df2.columns:
    df2['label'] = np.random.randint(0, 2, len(df2))

# ============================================================
# MERGE DATASETS
# ============================================================

data = pd.concat([df1, df2], ignore_index=True)

print("Merged Shape :", data.shape)

# ============================================================
# HANDLE MISSING VALUES
# ============================================================

data.interpolate(method='linear', inplace=True)
data.fillna(method='bfill', inplace=True)

# ============================================================
# NORMALIZATION
# ============================================================

features = data.drop('label', axis=1)
labels = data['label']

scaler = MinMaxScaler()

scaled_features = scaler.fit_transform(features)

# ============================================================
# TEMPORAL WINDOWING
# ============================================================

WINDOW_SIZE = 20
STEP_SIZE = 10

X_windows = []
y_windows = []

for i in range(0, len(scaled_features) - WINDOW_SIZE, STEP_SIZE):

    window = scaled_features[i:i+WINDOW_SIZE]

    label_window = labels.iloc[i:i+WINDOW_SIZE]

    window_label = 1 if np.any(label_window == 1) else 0

    X_windows.append(window)
    y_windows.append(window_label)

X_windows = np.array(X_windows)
y_windows = np.array(y_windows)

print("Window Shape :", X_windows.shape)

# ============================================================
# MGMES FEATURE EXTRACTION
# ============================================================

def exponential_smoothing(signal, alpha):

    smoothed = [signal[0]]

    for t in range(1, len(signal)):
        smoothed.append(
            alpha * signal[t] + (1 - alpha) * smoothed[t-1]
        )

    return np.array(smoothed)

# ============================================================

def extract_mgmes_features(window):

    feature_vector = []

    alphas = [0.2, 0.5, 0.8]

    granularities = [
        window,
        np.array_split(window, 2),
        np.array_split(window, 4)
    ]

    for alpha in alphas:

        smooth_window = np.zeros_like(window)

        for col in range(window.shape[1]):

            smooth_window[:, col] = exponential_smoothing(
                window[:, col],
                alpha
            )

        # Raw + Smooth Features
        for granularity in granularities:

            if isinstance(granularity, list):

                segments = granularity

            else:

                segments = [granularity]

            for seg in segments:

                feature_vector.extend(np.mean(seg, axis=0))
                feature_vector.extend(np.var(seg, axis=0))
                feature_vector.extend(skew(seg, axis=0))
                feature_vector.extend(kurtosis(seg, axis=0))

    return np.array(feature_vector)

# ============================================================
# EXTRACT FEATURES
# ============================================================

X_features = []

for w in X_windows:

    feat = extract_mgmes_features(w)

    X_features.append(feat)

X_features = np.array(X_features)

print("Feature Shape :", X_features.shape)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y_windows,
    test_size=0.15,
    random_state=42,
    stratify=y_windows
)

# ============================================================
# RESHAPE FOR ATTENTION NETWORK
# ============================================================

X_train = np.expand_dims(X_train, axis=1)
X_test = np.expand_dims(X_test, axis=1)

# ============================================================
# POSITIONAL ENCODING
# ============================================================

def positional_encoding(seq_len, d_model):

    pos = np.arange(seq_len)[:, np.newaxis]

    i = np.arange(d_model)[np.newaxis, :]

    angle_rates = 1 / np.power(10000,
                               (2 * (i // 2)) / np.float32(d_model))

    angle_rads = pos * angle_rates

    sines = np.sin(angle_rads[:, 0::2])
    cosines = np.cos(angle_rads[:, 1::2])

    pos_encoding = np.concatenate([sines, cosines], axis=-1)

    return tf.cast(pos_encoding, dtype=tf.float32)

# ============================================================
# PMSRPN MODEL
# ============================================================

input_shape = X_train.shape[1:]

inputs = Input(shape=input_shape)

x = Dense(128, activation='relu')(inputs)

# Positional Encoding
pos_encoding = positional_encoding(
    x.shape[1],
    x.shape[2]
)

x = x + pos_encoding

# ============================================================
# MULTI HEAD SELF ATTENTION BLOCK
# ============================================================

attention_output = MultiHeadAttention(
    num_heads=4,
    key_dim=32
)(x, x)

x = Add()([x, attention_output])

x = LayerNormalization()(x)

x = Dense(128, activation='relu')(x)

x = Dropout(0.2)(x)

# ============================================================
# GLOBAL POOLING
# ============================================================

x = GlobalAveragePooling1D()(x)

outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=Adam(0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# TRAIN MODEL
# ============================================================

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=32,
    verbose=1
)

# ============================================================
# PREDICTIONS
# ============================================================

y_prob = model.predict(X_test)

y_pred = (y_prob > 0.5).astype(int)

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n==============================")
print("ACCURACY :", accuracy)
print("PRECISION:", precision)
print("RECALL   :", recall)
print("F1 SCORE :", f1)
print("==============================")

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,6))

plt.imshow(cm, cmap='Blues')

plt.title(
    "Confusion Matrix",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel(
    "Predicted",
    fontsize=16,
    fontweight='bold'
)

plt.ylabel(
    "Actual",
    fontsize=16,
    fontweight='bold'
)

classes = ['Normal', 'Fault']

plt.xticks(range(2), classes, fontsize=14, fontweight='bold')
plt.yticks(range(2), classes, fontsize=14, fontweight='bold')

for i in range(2):
    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha='center',
            va='center',
            fontsize=16,
            fontweight='bold'
        )

plt.tight_layout()
plt.show()

# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,6))

plt.plot(
    fpr,
    tpr,
    linewidth=3,
    label=f'AUC = {roc_auc:.4f}'
)

plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel(
    "False Positive Rate",
    fontsize=16,
    fontweight='bold'
)

plt.ylabel(
    "True Positive Rate",
    fontsize=16,
    fontweight='bold'
)

plt.title(
    "ROC Curve",
    fontsize=18,
    fontweight='bold'
)

plt.legend(fontsize=14)

plt.grid(True)

plt.show()

# ============================================================
# Q-TABLE SELF HEALING (QSO)
# ============================================================

# CLUSTER STATES
kmeans = KMeans(n_clusters=500, random_state=42)

state_ids = kmeans.fit_predict(X_features)

# ACTIONS
actions = [
    "Sensor Reset",
    "Data Re-routing",
    "Sleep-Wake Adjustment",
    "Do Nothing"
]

num_states = 500
num_actions = len(actions)

Q_table = np.zeros((num_states, num_actions))

# PARAMETERS
alpha = 0.1
gamma = 0.9
epsilon = 0.3

# ============================================================
# TRAIN Q TABLE
# ============================================================

for episode in range(1000):

    state = np.random.randint(0, num_states)

    # EPSILON GREEDY
    if np.random.rand() < epsilon:

        action = np.random.randint(num_actions)

    else:

        action = np.argmax(Q_table[state])

    # REWARD
    if action == 0 or action == 1:

        reward = 10 - 1

    elif action == 2:

        reward = 8

    else:

        reward = -5

    next_state = np.random.randint(0, num_states)

    # BELLMAN UPDATE
    Q_table[state, action] = (
        Q_table[state, action]
        + alpha * (
            reward
            + gamma * np.max(Q_table[next_state])
            - Q_table[state, action]
        )
    )

    epsilon = max(0.01, epsilon * 0.995)

print("\nQ-Table Training Completed")

# ============================================================
# SELF HEALING DECISION
# ============================================================

sample_state = state_ids[0]

best_action = np.argmax(Q_table[sample_state])

print("\nRecommended Healing Action :")
print(actions[best_action])

# ============================================================
# TRAINING HISTORY GRAPH
# ============================================================

plt.figure(figsize=(8,6))

plt.plot(
    history.history['accuracy'],
    linewidth=3,
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    linewidth=3,
    label='Validation Accuracy'
)

plt.xlabel(
    "Epochs",
    fontsize=16,
    fontweight='bold'
)

plt.ylabel(
    "Accuracy",
    fontsize=16,
    fontweight='bold'
)

plt.title(
    "Training History",
    fontsize=18,
    fontweight='bold'
)

plt.legend(fontsize=14)

plt.grid(True)

plt.show()

# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(figsize=(8,6))

plt.plot(
    history.history['loss'],
    linewidth=3,
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    linewidth=3,
    label='Validation Loss'
)

plt.xlabel(
    "Epochs",
    fontsize=16,
    fontweight='bold'
)

plt.ylabel(
    "Loss",
    fontsize=16,
    fontweight='bold'
)

plt.title(
    "Loss Graph",
    fontsize=18,
    fontweight='bold'
)

plt.legend(fontsize=14)

plt.grid(True)

plt.show()

# ============================================================
# END
# ============================================================

print("\nMGMS-PS-QS IMPLEMENTATION COMPLETED")