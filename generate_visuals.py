import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix

os.makedirs("outputs", exist_ok=True)

model = load_model(
    "models/digit_cnn.keras"
)

(_, _), (X_test, y_test) = mnist.load_data()

X_test = X_test / 255.0
X_test = X_test.reshape(-1,28,28,1)

predictions = model.predict(X_test)

y_pred = np.argmax(
    predictions,
    axis=1
)

# Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.savefig(
    "outputs/confusion_matrix.png"
)

plt.close()

# Error Analysis

misclassified = np.where(
    y_pred != y_test
)[0]

plt.figure(figsize=(12,8))

for i in range(9):

    idx = misclassified[i]

    plt.subplot(
        3,
        3,
        i+1
    )

    plt.imshow(
        X_test[idx].reshape(28,28),
        cmap="gray"
    )

    plt.title(
        f"A:{y_test[idx]} P:{y_pred[idx]}"
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/error_analysis.png"
)

plt.close()

print(
    "Visuals Generated Successfully"
)