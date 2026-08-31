import os
import random
import csv

BASE_DIR = os.path.abspath("dataset")

HEMORRHAGIC_DIR = os.path.join(BASE_DIR, "Data", "Hemorrhagic")
NORMAL_DIR = os.path.join(BASE_DIR, "Data", "NORMAL")

TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
VAL_CSV = os.path.join(BASE_DIR, "validation.csv")
TEST_CSV = os.path.join(BASE_DIR, "test.csv")

random.seed(42)


def collect_images(folder, label):
    images = []

    for root, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(".jpg"):
                path = os.path.abspath(os.path.join(root, file))
                images.append((path, label))

    return images


print("Collecting images...")

hemorrhagic_images = collect_images(HEMORRHAGIC_DIR, 1)
normal_images = collect_images(NORMAL_DIR, 0)

print("Hemorrhagic images:", len(hemorrhagic_images))
print("Normal images:", len(normal_images))

all_images = hemorrhagic_images + normal_images

random.shuffle(all_images)

total = len(all_images)

train_end = int(total * 0.70)
val_end = train_end + int(total * 0.15)

train_data = all_images[:train_end]
val_data = all_images[train_end:val_end]
test_data = all_images[val_end:]


def save_csv(filename, data):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label"])

        for path, label in data:
            writer.writerow([path, label])


save_csv(TRAIN_CSV, train_data)
save_csv(VAL_CSV, val_data)
save_csv(TEST_CSV, test_data)

print()
print("Dataset preparation completed!")
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Testing images:", len(test_data))

print()
print("CSV files created successfully.")