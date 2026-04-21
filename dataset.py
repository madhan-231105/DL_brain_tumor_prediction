
import os

train_path = "data/Training"
for cls in os.listdir(train_path):
    print(cls, len(os.listdir(os.path.join(train_path, cls))))
