import os
import shutil
import random

# ============================================================
# CCSN DATASET LOCATION
# ============================================================

SOURCE = r"C:\Users\JAYASURYA\Downloads\CCSN\CCSN_v2"

# ============================================================
# DESTINATION
# ============================================================

DESTINATION = r"C:\Users\JAYASURYA\Downloads\Cloud_Dataset"

# ============================================================
# CCSN FOLDER NAME -> CLOUD CLASS NAME
# ============================================================

classes = {
    "Ci": "Cirrus",
    "Cu": "Cumulus",
    "St": "Stratus"
}

# ============================================================
# TRAINING RATIO
# 80% TRAINING
# 20% TESTING
# ============================================================

TRAIN_RATIO = 0.80

# ============================================================
# CREATE TRAIN AND TEST FOLDERS
# ============================================================

for class_name in classes.values():

    train_path = os.path.join(
        DESTINATION,
        "train",
        class_name
    )

    test_path = os.path.join(
        DESTINATION,
        "test",
        class_name
    )

    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)


# ============================================================
# PROCESS EACH CLOUD CLASS
# ============================================================

for ccsn_folder, class_name in classes.items():

    source_path = os.path.join(
        SOURCE,
        ccsn_folder
    )

    print("\n======================================")
    print("Processing:", class_name)
    print("Source:", source_path)
    print("======================================")

    # Check whether folder exists
    if not os.path.isdir(source_path):

        print("ERROR: Folder not found!")
        continue

    # ========================================================
    # FIND IMAGE FILES
    # ========================================================

    image_files = []

    for filename in os.listdir(source_path):

        file_path = os.path.join(
            source_path,
            filename
        )

        if os.path.isfile(file_path):

            extension = os.path.splitext(filename)[1].lower()

            if extension in (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff"
            ):

                image_files.append(filename)

    print("Images found:", len(image_files))

    # ========================================================
    # CHECK FOR EMPTY FOLDER
    # ========================================================

    if len(image_files) == 0:

        print("WARNING: No image files found!")
        continue

    # ========================================================
    # SHUFFLE IMAGES
    # ========================================================

    random.shuffle(image_files)

    # ========================================================
    # SPLIT 80% TRAIN / 20% TEST
    # ========================================================

    train_count = int(
        len(image_files) * TRAIN_RATIO
    )

    train_images = image_files[:train_count]

    test_images = image_files[train_count:]

    # ========================================================
    # DESTINATION PATHS
    # ========================================================

    train_path = os.path.join(
        DESTINATION,
        "train",
        class_name
    )

    test_path = os.path.join(
        DESTINATION,
        "test",
        class_name
    )

    # ========================================================
    # COPY TRAINING IMAGES
    # ========================================================

    for filename in train_images:

        source_file = os.path.join(
            source_path,
            filename
        )

        destination_file = os.path.join(
            train_path,
            filename
        )

        shutil.copy2(
            source_file,
            destination_file
        )

    # ========================================================
    # COPY TESTING IMAGES
    # ========================================================

    for filename in test_images:

        source_file = os.path.join(
            source_path,
            filename
        )

        destination_file = os.path.join(
            test_path,
            filename
        )

        shutil.copy2(
            source_file,
            destination_file
        )

    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    print("Training images:", len(train_images))
    print("Testing images :", len(test_images))


# ============================================================
# COMPLETED
# ============================================================

print("\n")
print("==========================================")
print("       DATASET ORGANIZATION COMPLETED")
print("==========================================")

print("\nDataset created at:")
print(DESTINATION)

print("\nExpected folder structure:")
print("""
Cloud_Dataset
│
├── train
│   ├── Cirrus
│   ├── Cumulus
│   └── Stratus
│
└── test
    ├── Cirrus
    ├── Cumulus
    └── Stratus
""")