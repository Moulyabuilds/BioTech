
import os
import sqlite3
from datetime import datetime

import numpy as np
import onnxruntime as ort
from PIL import Image

import sys
import subprocess
from pathlib import Path

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join(
    app.root_path,
    "models",
    "biotech_resnet50.onnx"
)

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

CLASS_NAMES = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]

def tf_preprocess_input(image):
    image = image[..., ::-1].copy()
    image[..., 0] -= 103.939
    image[..., 1] -= 116.779
    image[..., 2] -= 123.680
    return image

def predict_fingerprint(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    image_array = tf_preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = session.run(
        None,
        {input_name: image_array}
    )[0][0]

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "blood_group": CLASS_NAMES[index],
            "confidence": round(float(predictions[index]) * 100, 2)
        })

    return results

print("BioTech ONNX model loaded successfully!")

def capture_fingerprint():
    capture_script = os.path.join(app.root_path, "capture_fingerprint.py")

    result = subprocess.run(
        [sys.executable, capture_script],
        cwd=app.root_path,
        capture_output=True,
        text=True,
        timeout=150
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    parser_script = os.path.join(app.root_path, "check_fingerprint.py")

    subprocess.run(
        [sys.executable, parser_script],
        cwd=app.root_path,
        check=True,
        timeout=30
    )

    raw_path = os.path.join(app.root_path, "fingerprint_image.raw")
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], "sensor_fingerprint.png")

    raw = Path(raw_path).read_bytes()

    if len(raw) != 36864:
        raise RuntimeError(f"Unexpected fingerprint image size: {len(raw)} bytes")

    pixels = []
    for byte in raw:
        pixels.append((byte >> 4) * 17)
        pixels.append((byte & 0x0F) * 17)

    image = Image.new("L", (256, 288))
    image.putdata(pixels)
    image.save(image_path)

    return image_path

app.config["SECRET_KEY"] = "biotech-development"
app.config["UPLOAD_FOLDER"] = "/tmp/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs("/tmp/uploads", exist_ok=True)
os.makedirs("/tmp/database", exist_ok=True)

DATABASE = "/tmp/database/biotech.db"


# DATABASE SETUP
def init_database():
    connection = sqlite3.connect(DATABASE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT,
            confidence REAL,
            created_at TEXT
        )
    """)

    connection.commit()
    connection.close()


init_database()



# HOME PAGE
@app.route("/", methods=["GET", "POST"])
def index():

    results = None
    error = None

    if request.method == "POST":

        file = request.files.get("fingerprint")

        if not file or file.filename == "":
            error = "Please select a fingerprint image."

        elif not file.filename.lower().endswith(
            (".bmp", ".png", ".jpg", ".jpeg")
        ):
            error = "Upload a BMP, PNG or JPG image."

        else:
            filename = (
                datetime.now().strftime("%Y%m%d%H%M%S%f")
                + "."
                + file.filename.rsplit(".", 1)[1].lower()
            )

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"], filename
            )

            try:
                file.save(filepath)
                results = predict_fingerprint(filepath)

                connection = sqlite3.connect(DATABASE)

                connection.execute(
                    """
                    INSERT INTO predictions
                    (filename, prediction, confidence, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        filename,
                        results[0]["blood_group"],
                        results[0]["confidence"],
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    )
                )

                connection.commit()
                connection.close()
                print("Prediction:", results)

            except Exception as e:
                print("Prediction error:", e)
                error = "Unable to analyze this fingerprint image. Please try another image."

    return render_template(
        "index.html",
        results=results,
        error=error
    )
@app.route("/capture", methods=["POST"])
def capture():
    try:
        image_path = capture_fingerprint()

        results = predict_fingerprint(image_path)

        print("HARDWARE PREDICTION RESULTS:", results)

        connection = sqlite3.connect(DATABASE)
        connection.execute(
            """
            INSERT INTO predictions
            (filename, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                os.path.basename(image_path),
                results[0]["blood_group"],
                results[0]["confidence"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )
        connection.commit()
        connection.close()

        return render_template(
            "index.html",
            results=None,
            hardware_results=results,
            error=None,
            scroll_to_hardware=True
        )

        
    except Exception as e:
        print("Hardware capture error:", e)
        return render_template(
            "index.html",
            results=None,
            error="Fingerprint capture failed. Check the sensor and ESP32 connection."
        )

# PREDICTION HISTORY
@app.route("/history")
def history():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    records = connection.execute(
        "SELECT * FROM predictions ORDER BY id DESC"
    ).fetchall()

    connection.close()

    return render_template("history.html", records=records)


# ABOUT PAGE
@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
