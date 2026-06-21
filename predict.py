from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
import numpy as np

# Load Model
model = load_model("models/digit_cnn.keras")

# Load Test Data
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Select One Image
img = X_test[0]

# Preprocess
img_input = img / 255.0

img_input = img_input.reshape(1,28,28,1)

# Predict
prediction = model.predict(img_input)

digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("Actual Digit:", y_test[0])

print("Predicted Digit:", digit)

print("Confidence:", round(confidence,2), "%")