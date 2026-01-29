import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# Add src folder to Python path
import sys
project_root = os.path.dirname(os.path.abspath(__file__))
src_folder = os.path.join(project_root, "src")
sys.path.append(src_folder)

from data_loader import create_dataset_from_files, list_spectrogram_files

# ----- Paths -----
MODEL_PATH = "model.h5"
TEST_DIR = "data/spectrogram/test"  # folder with .npy test files
BATCH_SIZE = 16

# ----- Load model -----
model = tf.keras.models.load_model(MODEL_PATH)
print(f"Loaded model from {MODEL_PATH}")

# ----- Load test dataset -----
test_files = list_spectrogram_files(TEST_DIR)
if not test_files:
    raise RuntimeError(f"No test files found in {TEST_DIR}")
test_ds = create_dataset_from_files(test_files, batch_size=BATCH_SIZE, shuffle=False)
print(f"Loaded {len(test_files)} test samples")

# ----- Predict -----
y_true = []
y_pred = []

for x_batch, y_batch in test_ds:
    preds = model.predict(x_batch, verbose=0)  # shape: (batch_size, 1)
    preds_labels = (preds > 0.5).astype(int).flatten()  # Correct binary prediction
    y_pred.extend(preds_labels)
    y_true.extend(y_batch.numpy())

# ----- Metrics -----
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["real", "fake"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

