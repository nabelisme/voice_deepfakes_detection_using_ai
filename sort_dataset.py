import os
import shutil

# ----- PATHS -----
BASE_DATA_PATH = "data"
PROTOCOL_PATH = "ASVspoof2019_LA_cm_protocols"

# Map folder names to protocol files
FILES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "test": "ASVspoof2019.LA.cm.eval.trl.txt"
}

def read_protocol(protocol_file):
    mapping = {}  # filename -> real/fake

    with open(protocol_file, "r") as f:
        for line in f:
            parts = line.strip().split()

            audio_name = parts[1]  # example: LA_T_1138215
            label = parts[-1]      # bonafide / spoof

            mapping[audio_name] = label

    return mapping

def sort_audio(set_name):
    print(f"\nSorting {set_name.upper()} data...")

    protocol_file = os.path.join(PROTOCOL_PATH, FILES[set_name])
    label_map = read_protocol(protocol_file)

    src_folder = os.path.join(BASE_DATA_PATH, set_name)
    dst_real = os.path.join(src_folder, "real")
    dst_fake = os.path.join(src_folder, "fake")

    # Make sure folders exist
    os.makedirs(dst_real, exist_ok=True)
    os.makedirs(dst_fake, exist_ok=True)

    for file in os.listdir(src_folder):
        if file.endswith(".flac"):
            file_no_ext = file.replace(".flac", "")

            if file_no_ext in label_map:
                label = label_map[file_no_ext]

                src = os.path.join(src_folder, file)

                if label == "bonafide":
                    dst = os.path.join(dst_real, file)
                else:
                    dst = os.path.join(dst_fake, file)

                print(f"Moving: {file} → {dst}")
                shutil.move(src, dst)

    print(f"Done sorting {set_name} set!")

# ----- RUN -----
for split in ["train", "dev", "test"]:
    sort_audio(split)

print("\nALL DONE 🎉")
