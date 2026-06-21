from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt

model = load_model("models/digit_cnn.keras")

(_, _), (X_test, y_test) = mnist.load_data()

X_test_norm = X_test / 255.0
X_test_norm = X_test_norm.reshape(-1,28,28,1)

predictions = model.predict(X_test_norm)

y_pred = np.argmax(predictions, axis=1)

misclassified = np.where(y_pred != y_test)[0]

print("Total Misclassified:", len(misclassified))

plt.figure(figsize=(12,8))

for i in range(9):

    idx = misclassified[i]

    plt.subplot(3,3,i+1)

    plt.imshow(X_test[idx], cmap="gray")

    plt.title(
        f"Actual:{y_test[idx]}\nPred:{y_pred[idx]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()