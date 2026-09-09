import os
import shutil
import random

# Where your downloaded CCSN dataset is located
SOURCE = r"C:\Users\JAYASURYA\Downloads\CCSN\CCSN_v2"

# Your project dataset folder
DESTINATION = r"C:\Users\JAYASURYA\Desktop\Cloud_Pooling_Project\dataset"

# Cloud folders we need
cloud_types = {
    "Ci": "cirrus",
    "Cu": "cumulus",
    "St": "stratus"
}

# 80% images for training
# 20% images for testing
train_ratio = 0.8

for source_folder, cloud_name in cloud_types.items():

    source_path = os.path.join(SOURCE, source_folder)

    train_path = os.path.join(
        DESTINATION, "train", cloud_name
    )

    test_path = os.path.join(
        DESTINATION, "test", cloud_name
    )

    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    images = [
        file for file in os.listdir(source_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split = int(len(images) * train_ratio)

    train_images = images[:split]
    test_images = images[split:]

    for image in train_images:
        shutil.copy(
            os.path.join(source_path, image),
            os.path.join(train_path, image)
        )

    for image in test_images:
        shutil.copy(
            os.path.join(source_path, image),
            os.path.join(test_path, image)
        )

    print(
        cloud_name,
        "→",
        len(train_images),
        "training images,",
        len(test_images),
        "testing images"
    )

print("\nDataset preparation completed!")