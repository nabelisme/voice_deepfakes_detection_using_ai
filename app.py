import os
import csv
from datetime import datetime

import numpy as np
import tensorflow as tf
import librosa
from flask import Flask, render_template, request, url_for, send_from_directory

# -----------------------------
# App setup
# -----------------------------
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
LOG_FOLDER = "logs"
MODEL_PATH = "model.h5"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -----------------------------
# Load model
# -----------------------------
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# Import spectrogram utilities
# -----------------------------
import sys
project_root = os.path.dirname(os.path.abspath(__file__))
src_folder = os.path.join(project_root, "src")
sys.path.append(src_folder)

from generate_spectrogram import mel_spectrogram

# -----------------------------
# Config
# -----------------------------
MAX_DURATION = 10.0   # seconds
MIN_DURATION = 1.0    # seconds

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return render_template("index.html", result="No file uploaded")

    file = request.files["audio"]

    if file.filename == "":
        return render_template("index.html", result="No file selected")

    # -----------------------------
    # WAV-only validation
    # -----------------------------
    if not file.filename.lower().endswith(".wav"):
        return render_template(
            "index.html",
            result="Invalid file format",
            confidence="Only WAV files are supported"
        )

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    try:
        # -----------------------------
        # Load audio
        # -----------------------------
        wav, sr = librosa.load(file_path, sr=None)
        duration = librosa.get_duration(y=wav, sr=sr)

        # -----------------------------
        # Duration validation
        # -----------------------------
        if duration < MIN_DURATION or duration > MAX_DURATION:
            return render_template(
                "index.html",
                result="Invalid audio length",
                confidence=f"Duration must be {MIN_DURATION}-{MAX_DURATION} seconds"
            )

        # -----------------------------
        # Spectrogram
        # -----------------------------
        spec = mel_spectrogram(wav, sr)
        spec = np.expand_dims(spec, axis=0)  # (1, 128, 128, 1)

        # -----------------------------
        # Prediction
        # -----------------------------
        pred = model.predict(spec)[0][0]

        if pred >= 0.5:
            result = "Fake"
            confidence_val = pred * 100
        else:
            result = "Real"
            confidence_val = (1 - pred) * 100

        confidence_val = round(confidence_val, 2)

        # -----------------------------
        # Save logs
        # -----------------------------
        log_path = os.path.join(LOG_FOLDER, "predictions.csv")
        file_exists = os.path.isfile(log_path)

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["filename", "result", "confidence", "timestamp"])
            writer.writerow([
                os.path.basename(file_path),
                result,
                confidence_val,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])

        # -----------------------------
        # Render template
        # -----------------------------
        return render_template(
            "index.html",
            result=result,
            confidence=f"{confidence_val}%",
            file_url=url_for('uploaded_file', filename=os.path.basename(file_path))
        )

    except Exception as e:
        return render_template(
            "index.html",
            result="Error processing file",
            confidence=str(e)
        )


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# -----------------------------
# Run app
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
