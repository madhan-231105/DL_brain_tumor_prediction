# predict.py
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "efficientnetb3_best.h5")
TEST_DIR = os.path.join(BASE_DIR, "data", "Testing")

IMG_SIZE = (224, 224)

# Load model
model = load_model(MODEL_PATH)
print("Loaded model:", MODEL_PATH)

# Get class mapping from test folder (flow_from_directory)
datagen = ImageDataGenerator(rescale=1.0/255.0)
tmp_gen = datagen.flow_from_directory(TEST_DIR, target_size=IMG_SIZE, batch_size=1, class_mode="categorical", shuffle=False)
idx_to_class = {v: k for k, v in tmp_gen.class_indices.items()}
print("Class mapping:", idx_to_class)

# TTA transforms: original + horizontal flip
def tta_predict(img_path, model, tta_transforms=None):
    if tta_transforms is None:
        tta_transforms = ["original", "hflip"]

    preds = []
    orig = image.load_img(img_path, target_size=IMG_SIZE)
    orig_arr = image.img_to_array(orig) / 255.0

    for t in tta_transforms:
        if t == "original":
            arr = orig_arr
        elif t == "hflip":
            arr = np.flip(orig_arr, axis=1)
        else:
            arr = orig_arr
        arr = np.expand_dims(arr, axis=0)
        p = model.predict(arr)
        preds.append(p[0])

    avg = np.mean(preds, axis=0)
    return avg

def predict_from_path(img_path):
    probs = tta_predict(img_path, model)
    idx = int(np.argmax(probs))
    class_name = idx_to_class[idx]
    confidence = float(probs[idx] * 100)
    return class_name, round(confidence, 2), probs

# CLI test
if __name__ == "__main__":
    # Replace with a test image path or prompt for one
    test_image = input("Enter path to image (or press Enter to pick a sample from Testing/notumor): ").strip()
    if test_image == "":
        sample_dir = os.path.join(TEST_DIR, "notumor")
        files = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        if not files:
            raise SystemExit("No test images found in Testing/notumor")
        test_image = os.path.join(sample_dir, files[0])
    print("Predicting:", test_image)
    cls, conf, probs = predict_from_path(test_image)
    print(f"Prediction: {cls} ({conf}%)")
    print("All probs:", probs)
