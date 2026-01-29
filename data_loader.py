"""
Dataset utilities for the ASVspoof 2019 real/fake directory structure (using precomputed .npy spectrograms)
"""
import os
from typing import Callable, Iterable, List, Tuple

import numpy as np
import tensorflow as tf

LABEL_MAP = {"real": 0, "fake": 1}
TARGET_SHAPE = (128, 128, 1)


def list_spectrogram_files(root_dir: str) -> List[Tuple[str, int]]:
    """
    Walk directory and collect (file_path, label) tuples for .npy files.
    Expects folder names 'real' and 'fake'.
    """
    pairs: List[Tuple[str, int]] = []
    for label_name, label_id in LABEL_MAP.items():
        target_dir = os.path.join(root_dir, label_name)
        if not os.path.exists(target_dir):
            continue
        for fname in os.listdir(target_dir):
            if fname.lower().endswith(".npy"):
                pairs.append((os.path.join(target_dir, fname), label_id))
    return pairs


def _spec_from_path(file_path: str, label: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load precomputed mel-spectrogram from .npy file
    """
    spec = np.load(file_path)
    label_arr = np.array(label, dtype=np.int32)
    return spec, label_arr


def _make_generator(files: List[Tuple[str, int]]) -> Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]]:
    def generator():
        for path, label in files:
            yield _spec_from_path(path, label)
    return generator


def create_dataset_from_files(
    files: List[Tuple[str, int]],
    batch_size: int = 32,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """
    Build tf.data.Dataset from .npy spectrogram files.
    """
    output_signature = (
        tf.TensorSpec(shape=TARGET_SHAPE, dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    dataset = tf.data.Dataset.from_generator(
        _make_generator(files),
        output_signature=output_signature,
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(files))

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


