"""
src/generate_spectrogram.py

Batch generator that converts WAV files into fixed-size log-mel spectrogram
NumPy tensors and saves them as .npy files in data/spectrograms/ using the
same filename as the original WAV (but .npy extension).

Usage:
    python src/generate_spectrogram.py

Dependencies:
    pip install librosa numpy soundfile

Outputs:
    data/spectrograms/<split>/<label>/*.npy

Each saved array has shape (n_mels, target_frames, 1) and dtype float32.
"""

import os
import sys
import traceback
from typing import Tuple

import numpy as np
import librosa

# ---------- SETTINGS ----------
DATA_PATH = "data"                      # root where train/dev/test folders live
OUTPUT_PATH = os.path.join("data", "spectrograms")
SR = 16000                                # sample rate (Hz)
N_MELS = 128                              # mel bands
N_FFT = 1024                              # fft window size
HOP_LENGTH = 512                          # hop length
TARGET_FRAMES = 128                       # number of time frames to pad/trim to
SPLITS = ["train", "dev", "test"]
LABELS = ["real", "fake"]

# ---------- UTILITIES ----------

def load_audio(file_path: str, target_sr: int = SR) -> Tuple[np.ndarray, int]:
    """Load mono audio at target sample rate.

    Returns:
        wav (np.ndarray): 1-D float32 waveform
        sr (int): sample rate
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    wav, sr = librosa.load(file_path, sr=target_sr, mono=True)
    return wav.astype(np.float32), sr


def mel_spectrogram(
    wav: np.ndarray,
    sr: int,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    target_frames: int = TARGET_FRAMES,
) -> np.ndarray:
    """Compute log-mel spectrogram, normalize, and pad/trim to fixed size.

    Returns array of shape (n_mels, target_frames, 1) dtype=float32.
    """
    # Compute mel spectrogram (power)
    mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Normalize to zero mean / unit variance (small epsilon to avoid div0)
    mean = np.mean(log_mel)
    std = np.std(log_mel) + 1e-6
    log_mel = (log_mel - mean) / std

    # Pad or trim to target_frames along the time axis
    if log_mel.shape[1] < target_frames:
        pad_width = target_frames - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode="constant")
    else:
        log_mel = log_mel[:, :target_frames]

    # Add channel dimension
    log_mel = log_mel[..., np.newaxis].astype(np.float32)
    return log_mel


# ---------- MAIN PROCESS ----------

def process_all_wavs(data_path: str = DATA_PATH, out_path: str = OUTPUT_PATH):
    """Walk dataset folders, generate mel spectrograms and save as .npy

    Saved filename: <original_name>.npy
    """
    os.makedirs(out_path, exist_ok=True)

    total = 0
    skipped = 0
    errors = 0

    for split in SPLITS:
        for label in LABELS:
            in_folder = os.path.join(data_path, split, label)
            out_folder = os.path.join(out_path, split, label)
            os.makedirs(out_folder, exist_ok=True)

            if not os.path.isdir(in_folder):
                print(f"[WARN] Input folder does not exist, skipping: {in_folder}")
                continue

            for fname in sorted(os.listdir(in_folder)):
                if not fname.lower().endswith(".wav"):
                    continue

                wav_path = os.path.join(in_folder, fname)
                save_name = os.path.splitext(fname)[0] + ".npy"
                save_path = os.path.join(out_folder, save_name)

                # If already exists, skip to avoid recomputing
                if os.path.exists(save_path):
                    skipped += 1
                    continue

                try:
                    wav, sr = load_audio(wav_path, target_sr=SR)
                    spec = mel_spectrogram(wav, sr)
                    np.save(save_path, spec)
                    total += 1

                    if total % 100 == 0:
                        print(f"Processed {total} files... (latest: {save_path})")

                except Exception as e:
                    errors += 1
                    print(f"[ERROR] Failed processing {wav_path}: {e}")
                    traceback.print_exc()

    print("\nDone.")
    print(f"Total generated: {total}")
    print(f"Skipped (already existed): {skipped}")
    print(f"Errors: {errors}")


if __name__ == "__main__":
    print("Generating mel-spectrogram .npy dataset...")
    process_all_wavs()
    print("All finished.")
