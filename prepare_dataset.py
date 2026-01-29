import sys
import os

# Add project root to Python path so we can import modules from root folder
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from data_loader import list_spectrogram_files, create_dataset_from_files

# 1️⃣ Set root folders for your spectrogram data
train_root = "data/spectrograms/train"
dev_root = "data/spectrograms/dev"
test_root = "data/spectrograms/test"

# 2️⃣ List all .npy spectrogram files with labels
train_files = list_spectrogram_files(train_root)
dev_files = list_spectrogram_files(dev_root)
test_files = list_spectrogram_files(test_root)

print("Train samples:", len(train_files))
print("Dev samples:", len(dev_files))
print("Test samples:", len(test_files))

# 3️⃣ Create TensorFlow datasets ready for training
batch_size = 32

train_dataset = create_dataset_from_files(train_files, batch_size=batch_size, shuffle=True)
dev_dataset = create_dataset_from_files(dev_files, batch_size=batch_size, shuffle=False)
test_dataset = create_dataset_from_files(test_files, batch_size=batch_size, shuffle=False)

print("Datasets ready for training!")
