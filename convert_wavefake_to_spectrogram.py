# src/convert_wavefake_to_spectrogram.py
import os
import numpy as np
from tqdm import tqdm

from generate_spectrogram import load_audio, mel_spectrogram

# ---------- PATHS ----------
WAVEFAKE_ROOT = "data/wavefake"
SAVE_DIR = "data/spectrogram/train/fake"

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------- SETTINGS ----------
MAX_FILES = None  # set to e.g. 20000 for testing, or None for all

processed = 0

# ---------- WALK THROUGH WAVEFAKE ----------
for root, _, files in os.walk(WAVEFAKE_ROOT):
    for fname in files:
        if not fname.lower().endswith(".wav"):
            continue

        if MAX_FILES and processed >= MAX_FILES:
            break

        wav_path = os.path.join(root, fname)

        # avoid overwrite
        out_name = fname.replace(".wav", "_wavefake.npy")
        out_path = os.path.join(SAVE_DIR, out_name)
        if os.path.exists(out_path):
            continue

        try:
            wav, sr = load_audio(wav_path)
            spec = mel_spectrogram(wav, sr)
            np.save(out_path, spec)
            processed += 1
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")

print(f"✅ WaveFake conversion done. Saved {processed} spectrograms.")
