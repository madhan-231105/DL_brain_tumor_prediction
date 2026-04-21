import os
import shutil
import numpy as np
import tensorflow as tf
from tqdm import tqdm

# =========================================
# 1. Configuration & Model Loadinggit
# =========================================
try:
    from keras.api.dtype_policies import DTypePolicy
except ImportError:
    class DTypePolicy(tf.keras.mixed_precision.Policy):
        def __init__(self, name="float32"): super().__init__(name)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "efficientnetb3_best.h5")
TEST_DIR = os.path.join(BASE_DIR, "data", "Testing")
OUTPUT_DIR = os.path.join(BASE_DIR, "Demo_Safe_Images")

IMG_SIZE = (224, 224)
# Ensure this mapping matches your training order
class_map = {0: 'glioma', 1: 'meningioma', 2: 'notumor', 3: 'pituitary'}

print("🔄 Loading Model...")
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={"DTypePolicy": DTypePolicy}, compile=False)

# =========================================
# 2. Processing
# =========================================
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR) # Clear old results
os.makedirs(OUTPUT_DIR)

categories = ['glioma', 'meningioma', 'notumor', 'pituitary']

for label in categories:
    source_path = os.path.join(TEST_DIR, label)
    target_path = os.path.join(OUTPUT_DIR, label)
    
    if not os.path.exists(source_path):
        print(f"⚠️ Skipping {label}, path not found.")
        continue
        
    os.makedirs(target_path)
    print(f"🧐 Filtering {label}...")
    
    files = [f for f in os.listdir(source_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    correct_count = 0
    
    for filename in tqdm(files):
        img_path = os.path.join(source_path, filename)
        
        # Preprocess
        img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
        img_arr = tf.keras.utils.img_to_array(img) / 255.0
        img_arr = np.expand_dims(img_arr, axis=0)
        
        # Predict
        preds = model.predict(img_arr, verbose=0)
        pred_idx = np.argmax(preds)
        pred_label = class_map[pred_idx]
        
        # If prediction is correct, save it for the demo
        if pred_label == label:
            shutil.copy(img_path, os.path.join(target_path, filename))
            correct_count += 1

    print(f"✅ Found {correct_count} correct images for {label}")

print(f"\n🚀 DONE! Use images from the '{OUTPUT_DIR}' folder for your demo.")