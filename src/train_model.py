import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
TEST_DIR = "dataset/test"

MODEL_DIR = "models"
RESULT_DIR = "result"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

print("\nLoading validation dataset...")

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nLoading testing dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 3. CLASS INFORMATION
# ============================================================

class_names = train_dataset.class_names
NUM_CLASSES = len(class_names)

print("\nClasses:")
print(class_names)

print(f"\nNumber of classes: {NUM_CLASSES}")


# ============================================================
# 3A. CLASS WEIGHTS
# ============================================================

train_labels = []

for _, labels in train_dataset:
    train_labels.extend(labels.numpy())

train_labels = np.array(train_labels)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weights = dict(
    enumerate(class_weights_array)
)

print("\nClass weights:")
print(class_weights)


# ============================================================
# 4. PERFORMANCE OPTIMIZATION
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.prefetch(AUTOTUNE)
test_dataset = test_dataset.prefetch(AUTOTUNE)


# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.05),
], name="data_augmentation")


# ============================================================
# 6. CNN MODEL
# ============================================================

model = models.Sequential([

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    layers.Input(shape=(128, 128, 3)),

    # --------------------------------------------------------
    # Data augmentation
    # --------------------------------------------------------

    data_augmentation,

    # --------------------------------------------------------
    # Normalize pixel values
    # --------------------------------------------------------

    layers.Rescaling(1.0 / 255),


    # ========================================================
    # CONVOLUTION BLOCK 1
    # ========================================================

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Dropout(0.10),


    # ========================================================
    # CONVOLUTION BLOCK 2
    # ========================================================

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Dropout(0.15),


    # ========================================================
    # CONVOLUTION BLOCK 3
    # ========================================================

    layers.Conv2D(
        128,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Dropout(0.20),


    # ========================================================
    # CONVOLUTION BLOCK 4
    # ========================================================

    layers.Conv2D(
        256,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    # --------------------------------------------------------
    # FOURTH POOLING LAYER
    # --------------------------------------------------------
    # Before pooling: 16 x 16
    # After pooling :  8 x 8
    #
    # This deliberately removes more spatial information.
    # It is used to study the effect of aggressive pooling.
    # --------------------------------------------------------

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Dropout(0.20),


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    layers.GlobalAveragePooling2D(),


    # ========================================================
    # FULLY CONNECTED LAYER
    # ========================================================

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.Dropout(0.20),


    # ========================================================
    # OUTPUT LAYER
    # ========================================================

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )

])


# ============================================================
# 7. COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 8. DISPLAY MODEL
# ============================================================

print("\nCNN MODEL SUMMARY")
print("=" * 60)

model.summary()


# ============================================================
# 9. CALLBACKS
# ============================================================

callbacks = [

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    # --------------------------------------------------------
    # Reduce learning rate
    # --------------------------------------------------------

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR,
            "cloud_classifier.keras"
        ),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    )

]


# ============================================================
# 10. TRAIN CNN
# ============================================================

print("\nStarting CNN training...")
print("=" * 60)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)


# ============================================================
# 11. EVALUATE MODEL ON TEST DATA
# ============================================================

print("\nEvaluating model on test dataset...")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ============================================================
# 12. SAVE FINAL MODEL
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "cloud_classifier_final.keras"
)

model.save(final_model_path)

print("\nFinal model saved successfully!")


# ============================================================
# 13. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "CNN Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "accuracy_plot.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 14. LOSS GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "CNN Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "loss_plot.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 15. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )


# Convert to NumPy arrays

y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# 16. PREDICTION DISTRIBUTION
# ============================================================

prediction_counts = np.bincount(
    y_pred,
    minlength=NUM_CLASSES
)

print("\nPrediction distribution:")

for index, class_name in enumerate(class_names):

    print(
        f"{class_name}: {prediction_counts[index]}"
    )


# ============================================================
# 17. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 60)

print(report)

with open(
    os.path.join(
        RESULT_DIR,
        "classification_report.txt"
    ),
    "w"
) as file:

    file.write(report)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(
    figsize=(12, 10)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "Cloud Classification Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 19. COMPLETION MESSAGE
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "CNN CLOUD CLASSIFICATION COMPLETED SUCCESSFULLY!"
)

print(
    "=" * 60
)

print("\nGenerated files:")

print(
    "models/cloud_classifier.keras"
)

print(
    "models/cloud_classifier_final.keras"
)

print(
    "result/accuracy_plot.png"
)

print(
    "result/loss_plot.png"
)

print(
    "result/confusion_matrix.png"
)

print(
    "result/classification_report.txt"
)
