# evaluate_and_save_misclassified.py
import os, shutil, numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE, "data", "Testing")
MODEL_PATH = os.path.join(BASE, "model", "efficientnetb3_best.h5")  # or your model

out_dir = os.path.join(BASE, "misclassified")
shutil.rmtree(out_dir, ignore_errors=True)
os.makedirs(out_dir, exist_ok=True)

# generator to get class indices
datagen = ImageDataGenerator(rescale=1.0/255.0)
gen = datagen.flow_from_directory(TEST_DIR, target_size=(224,224), batch_size=1, class_mode='categorical', shuffle=False)
idx2class = {v:k for k,v in gen.class_indices.items()}

model = load_model(MODEL_PATH)
print("Loaded", MODEL_PATH)

y_true = gen.classes
filenames = gen.filenames  # relative to TEST_DIR
preds = model.predict(gen, steps=len(gen), verbose=1)
y_pred = np.argmax(preds, axis=1)

print("Confusion matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)
print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=[idx2class[i] for i in range(len(idx2class))]))

# Save misclassified images into folders for inspection
for i, (t, p) in enumerate(zip(y_true, y_pred)):
    if t != p:
        true_cls = idx2class[t]
        pred_cls = idx2class[p]
        src = os.path.join(TEST_DIR, filenames[i])
        dst_folder = os.path.join(out_dir, f"{true_cls}_as_{pred_cls}")
        os.makedirs(dst_folder, exist_ok=True)
        shutil.copy(src, os.path.join(dst_folder, os.path.basename(src)))

print(f"Saved misclassified images to {out_dir}")
