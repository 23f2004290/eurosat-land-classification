"""
EuroSAT Land Classification - CNN Model Training
================================================
Dataset: EuroSAT (10 land-use classes from Sentinel-2 satellite imagery)
Classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
         Pasture, PermanentCrop, Residential, River, SeaLake
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import json

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR    = "../EuroSAT"          # Path to unzipped EuroSAT dataset
MODEL_DIR   = "../backend/model"
IMG_SIZE    = (64, 64)
BATCH_SIZE  = 32
EPOCHS      = 30
NUM_CLASSES = 10

CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Data Generators ────────────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    zoom_range=0.1,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print("Class indices:", train_gen.class_indices)
# Save class mapping
with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(list(train_gen.class_indices.keys()), f)

# ── CNN Architecture ────────────────────────────────────────────────────────────
def build_cnn(input_shape=(64, 64, 3), num_classes=10):
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3,3), activation="relu", padding="same", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), activation="relu", padding="same"),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(256, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Classifier head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])
    return model

model = build_cnn()
model.summary()

# ── Compile ────────────────────────────────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ── Callbacks ──────────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "eurosat_cnn_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

# ── Train ──────────────────────────────────────────────────────────────────────
print("\n🚀 Starting training...\n")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ── Save Final Model ───────────────────────────────────────────────────────────
model.save(os.path.join(MODEL_DIR, "eurosat_cnn_final.keras"))
print(f"\n✅ Model saved to {MODEL_DIR}/")

# ── Plot Training History ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history["accuracy"],    label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"],    label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=150)
print("📊 Training plot saved.")

# ── Evaluate ───────────────────────────────────────────────────────────────────
val_loss, val_acc = model.evaluate(val_gen)
print(f"\n📈 Final Validation Accuracy: {val_acc*100:.2f}%")
