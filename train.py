"""
Train CNN on ASVspoof 2019 real/fake split using precomputed mel-spectrogram (.npy) inputs.
"""
import argparse
import os
from typing import Tuple
import sys
from collections import Counter

import tensorflow as tf
from sklearn.model_selection import train_test_split

# Add src folder to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
src_folder = os.path.join(project_root, "src")
sys.path.append(src_folder)

from data_loader import create_dataset_from_files, list_spectrogram_files
from model_cnn import build_cnn_model

tf.get_logger().setLevel("ERROR")


def split_files(root_dir: str, val_size: float = 0.2, seed: int = 42) -> Tuple[list, list]:
    files = list_spectrogram_files(root_dir)
    if not files:
        raise RuntimeError(f"No .npy spectrogram files found in {root_dir}. Check the dataset path.")
    train_files, val_files = train_test_split(
        files, test_size=val_size, stratify=[label for _, label in files], random_state=seed
    )
    return train_files, val_files


def compute_class_weights(file_list):
    labels = [label for _, label in file_list]
    counts = Counter(labels)

    real = counts[0]
    fake = counts[1]

    weight_real = (real + fake) / (2 * real)
    weight_fake = (real + fake) / (2 * fake)

    return {0: weight_real, 1: weight_fake}


def main():
    parser = argparse.ArgumentParser(description="Train CNN for voice deepfake detection.")
    parser.add_argument("--train_dir", default="data/spectrogram/train", help="Root directory for training data (.npy).")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--model_out", default="model.h5")
    args = parser.parse_args()

    train_files, val_files = split_files(args.train_dir, val_size=args.val_split)

    # Compute class weights
    class_weights = compute_class_weights(train_files)
    print("Class weights:", class_weights)

    train_ds = create_dataset_from_files(train_files, batch_size=args.batch_size, shuffle=True)
    val_ds = create_dataset_from_files(val_files, batch_size=args.batch_size, shuffle=False)

    model = build_cnn_model()
    model.optimizer.learning_rate.assign(args.learning_rate)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.model_out, monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    print(f"Training on {len(train_files)} samples, validating on {len(val_files)} samples...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    print("Training complete.")
    print("Best model saved to", os.path.abspath(args.model_out))

    # Print final metrics
    metrics = model.evaluate(val_ds, verbose=0)
    print(dict(zip(model.metrics_names, metrics)))


if __name__ == "__main__":
    main()



