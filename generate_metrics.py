import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# =========================================
# 1. Setup & Model Loading
# =========================================
try:
    from keras.api.dtype_policies import DTypePolicy
except ImportError:
    class DTypePolicy(tf.keras.mixed_precision.Policy):
        def __init__(self, name="float32"): super().__init__(name)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "efficientnetb3_best.h5")
TEST_DIR = os.path.join(BASE_DIR, "data", "Testing") # Ensure this path is correct
IMG_SIZE = (224, 224)

print("🔄 Loading model for evaluation...")
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={"DTypePolicy": DTypePolicy}, compile=False)

# =========================================
# 2. Load Test Data
# =========================================
# This automatically labels the images based on folder names
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    shuffle=False,
    image_size=IMG_SIZE,
    batch_size=32
)

class_names = test_ds.class_names # ['glioma', 'meningioma', 'notumor', 'pituitary']

# =========================================
# 3. Generate Predictions
# =========================================
print("📊 Running predictions on test set...")
y_true = []
y_pred = []

for images, labels in test_ds:
    # Normalize images
    images = images / 255.0
    preds = model.predict(images, verbose=0)
    
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# =========================================
# 4. Print Classification Report
# =========================================
print("\n📝 CLASSIFICATION REPORT")
print(classification_report(y_true, y_pred, target_names=class_names))

# =========================================
# 5. Confusion Matrix Visualization
# =========================================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Brain Tumor Classification Confusion Matrix')

# Save the plot so you can put it in your report
plt.savefig('confusion_matrix.png')
print("\n✅ Confusion Matrix saved as 'confusion_matrix.png'")
plt.show()