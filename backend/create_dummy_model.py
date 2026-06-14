"""
create_dummy_model.py
─────────────────────
Run this ONLY to test the Flask server BEFORE training your real model.
It creates an untrained (random) model so the web UI can be explored.
Delete this script once your real model is trained.
"""

import os, json
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_DIR   = "./model"
CLASS_NAMES = [
    "AnnualCrop","Forest","HerbaceousVegetation","Highway",
    "Industrial","Pasture","PermanentCrop","Residential",
    "River","SeaLake"
]

os.makedirs(MODEL_DIR, exist_ok=True)

model = models.Sequential([
    layers.Input(shape=(64,64,3)),
    layers.Conv2D(32,(3,3),activation="relu",padding="same"),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64,(3,3),activation="relu",padding="same"),
    layers.GlobalAveragePooling2D(),
    layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.save(os.path.join(MODEL_DIR, "eurosat_cnn_best.keras"))

with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f)

print("✅ Dummy model saved. Replace with your trained model after running train_model.py")
