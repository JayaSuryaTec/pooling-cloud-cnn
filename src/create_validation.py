import os
import shutil
import random
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
TEST_DIR = "dataset/test"
VALIDATION_RATIO = 0.20
TEST_RATIO = 0.10
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# Create validation folder
os.makedirs(VAL_DIR, exist_ok=True)

# Process each cloud class
for class_name in os.listdir(TRAIN_DIR):

    train_class_dir = os.path.join(TRAIN_DIR, class_name)
    val_class_dir = os.path.join(VAL_DIR, class_name)

    if not os.path.isdir(train_class_dir):
        continue

    os.makedirs(val_class_dir, exist_ok=True)

    # Get image files
    images = [
        file for file in os.listdir(train_class_dir)
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ]

    random.shuffle(images)

    # Select 20% for validation
    validation_count = int(len(images) * VALIDATION_RATIO)

    validation_images = images[:validation_count]

    # Move selected images
    for image in validation_images:

        source = os.path.join(train_class_dir, image)
        destination = os.path.join(val_class_dir, image)

        shutil.move(source, destination)

    print(
        f"{class_name}: "
        f"{len(validation_images)} images moved to validation"
    )

print("\nValidation dataset created successfully!")