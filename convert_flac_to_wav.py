import os
from pydub import AudioSegment

input_folder = "data"

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.endswith(".flac"):
            flac_path = os.path.join(root, file)
            wav_path = flac_path.replace(".flac", ".wav")

            print("Converting:", flac_path)
            sound = AudioSegment.from_file(flac_path, format="flac")
            sound.export(wav_path, format="wav")

            # Remove original FLAC after conversion
            os.remove(flac_path)

print("Done converting all files!")
