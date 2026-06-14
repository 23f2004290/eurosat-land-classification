"""
EuroSAT Classification - Flask Backend API
==========================================
Serves the web UI and exposes /predict endpoint.
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
import io
import base64

# ── App Setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "model", "eurosat_cnn_best.keras")
CLASS_FILE    = os.path.join(os.path.dirname(__file__), "model", "class_names.json")
IMG_SIZE      = (64, 64)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load Model & Classes ───────────────────────────────────────────────────────
print("⏳ Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded.")

with open(CLASS_FILE) as f:
    CLASS_NAMES = json.load(f)

CLASS_DESCRIPTIONS = {
    "AnnualCrop":             "Fields used for crops that are harvested and replanted each year.",
    "Forest":                 "Dense tree coverage — natural or managed forest land.",
    "HerbaceousVegetation":   "Grasslands, meadows, and low-growing plant cover.",
    "Highway":                "Major road infrastructure visible from satellite.",
    "Industrial":             "Industrial zones, factories, and manufacturing areas.",
    "Pasture":                "Grazing land used for livestock farming.",
    "PermanentCrop":          "Orchards, vineyards, and other perennial crop areas.",
    "Residential":            "Urban housing and suburban neighborhoods.",
    "River":                  "Rivers, streams, and linear water bodies.",
    "SeaLake":                "Open water — seas, lakes, and large reservoirs.",
}

CLASS_COLORS = {
    "AnnualCrop":             "#c9a84c",
    "Forest":                 "#2d6a4f",
    "HerbaceousVegetation":   "#74c69d",
    "Highway":                "#6c757d",
    "Industrial":             "#e76f51",
    "Pasture":                "#95d5b2",
    "PermanentCrop":          "#e9c46a",
    "Residential":            "#457b9d",
    "River":                  "#4cc9f0",
    "SeaLake":                "#023e8a",
}

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    allowed_ext = {"jpg", "jpeg", "png", "tif", "tiff", "bmp"}
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed_ext:
        return jsonify({"error": f"Unsupported file type: .{ext}"}), 400

    try:
        # Read & preprocess
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_resized = img.resize(IMG_SIZE)
        img_array  = np.array(img_resized, dtype=np.float32) / 255.0
        img_array  = np.expand_dims(img_array, axis=0)

        # Predict
        preds      = model.predict(img_array, verbose=0)[0]
        top_idx    = int(np.argmax(preds))
        top_class  = CLASS_NAMES[top_idx]
        confidence = float(preds[top_idx]) * 100

        # Build top-5 breakdown
        top5_indices = np.argsort(preds)[::-1][:5]
        breakdown = [
            {
                "class":       CLASS_NAMES[i],
                "probability": round(float(preds[i]) * 100, 2),
                "color":       CLASS_COLORS.get(CLASS_NAMES[i], "#999")
            }
            for i in top5_indices
        ]

        # Encode preview thumbnail
        thumb = img.resize((256, 256))
        buf   = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=85)
        thumb_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return jsonify({
            "prediction":   top_class,
            "confidence":   round(confidence, 2),
            "description":  CLASS_DESCRIPTIONS.get(top_class, ""),
            "color":        CLASS_COLORS.get(top_class, "#999"),
            "breakdown":    breakdown,
            "thumbnail":    f"data:image/jpeg;base64,{thumb_b64}",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify([
        {
            "name":        c,
            "description": CLASS_DESCRIPTIONS.get(c, ""),
            "color":       CLASS_COLORS.get(c, "#999")
        }
        for c in CLASS_NAMES
    ])


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
