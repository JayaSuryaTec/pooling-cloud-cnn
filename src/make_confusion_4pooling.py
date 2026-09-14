import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

TEST_DIR = "dataset/test"
MODEL_PATH = "models/cloud_classifier_4pooling.keras"
RESULT_PATH = "result/confusion_matrix_4pooling.png"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

class_names = [
    "Ac", "As", "Cb", "Cc", "Ci",
    "Cs", "Ct", "Cu", "Ns", "Sc", "St"
]

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

model = tf.keras.models.load_model(MODEL_PATH)

y_true = []
y_pred = []

for images, labels in test_dataset:
    predictions = model.predict(images, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - 4 Pooling Layers")

plt.tight_layout()
plt.savefig(RESULT_PATH, dpi=300)
plt.close()

print("Confusion matrix created successfully!")
print("Saved to:", RESULT_PATH)