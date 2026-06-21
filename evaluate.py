from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load Model
model = load_model("models/digit_cnn.keras")

# Load Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize
X_test = X_test / 255.0

# Reshape
X_test = X_test.reshape(-1, 28, 28, 1)

# Predictions
predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)

# Classification Report
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()