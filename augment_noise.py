# src/augment_noise.py
import os
import sys
import numpy as np
from tqdm import tqdm

# ----- Python path to find src modules -----
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_folder = os.path.join(project_root, "src")
sys.path.append(src_folder)

from generate_spectrogram import load_audio, mel_spectrogram
from utils.augment import add_background_noise

# ----- Paths -----
TRAIN_REAL_DIR = "data/train/real"  # original real audio
AUG_SAVE_DIR = "data/spectrogram/train/real"  # save augmented spectrograms here
os.makedirs(AUG_SAVE_DIR, exist_ok=True)

# How many augmented versions per original audio
AUG_PER_FILE = 3
NOISE_FACTOR = 0.003  # adjust for more or less noise

# ----- Loop through real audio -----
for fname in tqdm(os.listdir(TRAIN_REAL_DIR)):
    if not fname.lower().endswith(".wav"):
        continue
    path = os.path.join(TRAIN_REAL_DIR, fname)
    wav, sr = load_audio(path)

    # Save original spectrogram if not exists
    save_path = os.path.join(AUG_SAVE_DIR, fname.replace(".wav", ".npy"))
    if not os.path.exists(save_path):
        spec = mel_spectrogram(wav, sr)
        np.save(save_path, spec)

    # Create augmented versions with background noise
    for i in range(AUG_PER_FILE):
        save_aug_path = os.path.join(
            AUG_SAVE_DIR, fname.replace(".wav", f"_noise{i+1}.npy")
        )
        if os.path.exists(save_aug_path):
            continue  # skip if already exists

        noisy_wav = add_background_noise(wav, noise_factor=NOISE_FACTOR)
        spec_aug = mel_spectrogram(noisy_wav, sr)
        np.save(save_aug_path, spec_aug)

print("Noise augmentation completed!")
