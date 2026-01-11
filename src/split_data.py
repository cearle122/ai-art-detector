from sklearn.model_selection import train_test_split
import shutil
from pathlib import Path
import os

ai_images = list(Path("../data/AiArtData").glob("*"))
real_images = list(Path("../data/RealArt").glob("*"))

ai_train_val, ai_test = train_test_split(ai_images, test_size=0.15, random_state=42)
ai_train, ai_val = train_test_split(ai_train_val, test_size=0.176, random_state=42)

real_train_val, real_test = train_test_split(real_images, test_size=0.15, random_state=42)
real_train, real_val = train_test_split(real_train_val, test_size=0.176, random_state=42)

for split in ['train', 'val', 'test']:
    for cls in ['AI', 'Real']:
        os.makedirs(f"../data/split/{split}/{cls}", exist_ok=True)

for img in ai_train:
    shutil.copy(img, f"../data/split/train/AI/{img.name}")
for img in ai_val:
    shutil.copy(img, f"../data/split/val/AI/{img.name}")
for img in ai_test:
    shutil.copy(img, f"../data/split/test/AI/{img.name}")

for img in real_train:
    shutil.copy(img, f"../data/split/train/Real/{img.name}")
for img in real_val:
    shutil.copy(img, f"../data/split/val/Real/{img.name}")
for img in real_test:
    shutil.copy(img, f"../data/split/test/Real/{img.name}")

print("Done")