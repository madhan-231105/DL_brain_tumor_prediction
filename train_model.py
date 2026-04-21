# train_model.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import regularizers

# -------------------------
# Paths
# -------------------------
train_dir = "E:/DL PROJECT/brain_tumor_app/data/Training"
model_save_path = "E:/DL PROJECT/brain_tumor_app/model/brain_tumor_model.h5"

# -------------------------
# Parameters
# -------------------------
img_size = (224, 224)
batch_size = 32
num_classes = 4
epochs = 30

# -------------------------
# Data Generators with Augmentation + Validation Split
# -------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    validation_split=0.2   # 80% train, 20% validation
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)

print("Class indices:", train_data.class_indices)

# -------------------------
# Compute Class Weights
# -------------------------
labels = train_data.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# -------------------------
# Base Model (Transfer Learning - ResNet50)
# -------------------------
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# -------------------------
# Custom Classification Head
# -------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation="relu", kernel_regularizer=regularizers.l2(0.01))(x)
x = Dropout(0.3)(x)
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------
# Compile Model
# -------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------
# Callbacks
# -------------------------
checkpoint = ModelCheckpoint(model_save_path, monitor="val_accuracy", save_best_only=True, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, verbose=1)

# -------------------------
# Training (Stage 1 - Train head only)
# -------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

print("✅ Stage 1 complete. Model saved to:", model_save_path)

# -------------------------
# Fine-tuning (Stage 2 - Unfreeze last layers of ResNet50)
# -------------------------
for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_finetune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

print("✅ Stage 2 fine-tuning complete. Final model saved to:", model_save_path)
